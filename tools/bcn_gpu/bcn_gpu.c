#include "bcn_gpu.h"

#include "bc6h_codec.h"
#include "bc7_codec.h"
#include "compute_gpu.h"
#include "envmap.h"

#include <SDL3/SDL.h>

#include <stdlib.h>
#include <string.h>

extern const ComputeShaders bcn_gpu_shaders;

enum {
	BATCH_BLOCKS = 65536, /* one dispatch encodes up to this many blocks */
	GROUP_BLOCKS = 64,    /* must match numthreads in the shaders */
	BATCHES = 8,          /* this many batches can be on the GPU at once */
	OUT_BYTES = 16,
	BC6H_TASK_BLOCKS = 1024, /* one task converts up to this many blocks to half floats */
	SPEED_SIZE = 1024,       /* the image of the speed measurement has this many pixels on each side */
	SPEED_MS = 200,          /* the speed measurement runs each encoder for at least this long */
};

_Static_assert(BATCH_BLOCKS <= UINT16_MAX + 1, "Batch.places can't hold every position");
_Static_assert(BATCH_BLOCKS * 16 == SPEED_SIZE * SPEED_SIZE, "the speed is measured on one full batch");

static const struct {
	const char* shader;
	uint32_t block_bytes; /* counts the input pixels, not the encoded block */
} CODECS[] = {
	[BCN_GPU_BC7] = { "bcn_gpu_bc7", 64 },
	[BCN_GPU_BC6H] = { "bcn_gpu_bc6h", BC6H_HALF_BLOCK * sizeof(uint16_t) },
};

/* This must match the cbuffer in the shaders. */
typedef struct Params {
	uint32_t block_count, zero, pad[2];
} Params;

/* A thread owns a batch from take_batch to finish_batch. */
typedef struct Batch {
	SDL_GPUTransferBuffer* upload;
	SDL_GPUTransferBuffer* download;
	SDL_GPUBuffer* source;
	SDL_GPUBuffer* encoded;
	/* For BC7, holds the position of each block in the GPU's buffers (see
	 * fill_bc7). NULL for BC6H, which keeps the blocks in order. */
	uint16_t* places;
	bool taken; /* `lock` protects this */
	/* start_batch sets these. */
	size_t first;
	uint32_t count;
	SDL_GPUFence* fence;
} Batch;

struct AeronBcnGpu {
	ComputeGpu gpu;
	BcnGpuCodec codec;
	SDL_GPUComputePipeline* pipeline;
	SDL_Mutex* lock;
	SDL_Condition* freed; /* is signaled when a batch becomes free */
	Batch batches[BATCHES];
};

/* Writes the pixels of `count` blocks, from block `first`, to `out`. When
 * `places` isn't NULL, the function chooses the position of each block in `out`
 * and writes it there. */
typedef void (*FillBlocks)(const void* context, size_t first, uint32_t count, void* out, uint16_t* places);

AeronBcnGpu* aeron_bcn_gpu_open(BcnGpuCodec codec) {
	AeronBcnGpu* gpu = calloc(1, sizeof *gpu);
	if (!gpu) {
		SDL_OutOfMemory();
		return NULL;
	}
	gpu->codec = codec;
	const char* shader = CODECS[codec].shader;
	bool ok = (gpu->lock = SDL_CreateMutex()) && (gpu->freed = SDL_CreateCondition()) &&
			  compute_gpu_open(&gpu->gpu, compute_shader_formats(&bcn_gpu_shaders, shader)) &&
			  (gpu->pipeline = compute_gpu_pipeline(&gpu->gpu, &bcn_gpu_shaders, shader, 1, GROUP_BLOCKS, 1));
	const uint64_t source_bytes = (uint64_t)BATCH_BLOCKS * CODECS[codec].block_bytes;
	const uint64_t out_bytes = (uint64_t)BATCH_BLOCKS * OUT_BYTES;
	for (int i = 0; ok && i < BATCHES; ++i) {
		Batch* b = &gpu->batches[i];
		ok = (b->upload = compute_gpu_transfer(&gpu->gpu, source_bytes, true)) &&
			 (b->download = compute_gpu_transfer(&gpu->gpu, out_bytes, false)) &&
			 (b->source = compute_gpu_buffer(&gpu->gpu, source_bytes, false)) &&
			 (b->encoded = compute_gpu_buffer(&gpu->gpu, out_bytes, true));
		if (ok && codec == BCN_GPU_BC7 && !(b->places = malloc(BATCH_BLOCKS * sizeof *b->places)))
			ok = SDL_OutOfMemory();
	}
	if (ok)
		return gpu;
	/* Closing can set another error, so keep the reason. */
	char reason[256];
	SDL_strlcpy(reason, SDL_GetError(), sizeof reason);
	aeron_bcn_gpu_close(gpu);
	SDL_SetError("%s", reason);
	return NULL;
}

void aeron_bcn_gpu_close(AeronBcnGpu* gpu) {
	if (!gpu)
		return;
	if (gpu->gpu.device) {
		for (int i = 0; i < BATCHES; ++i) {
			compute_gpu_release_transfer(&gpu->gpu, gpu->batches[i].upload);
			compute_gpu_release_transfer(&gpu->gpu, gpu->batches[i].download);
			compute_gpu_release(&gpu->gpu, gpu->batches[i].source);
			compute_gpu_release(&gpu->gpu, gpu->batches[i].encoded);
		}
		if (gpu->pipeline)
			SDL_ReleaseGPUComputePipeline(gpu->gpu.device, gpu->pipeline);
	}
	for (int i = 0; i < BATCHES; ++i)
		free(gpu->batches[i].places);
	compute_gpu_close(&gpu->gpu);
	SDL_DestroyCondition(gpu->freed);
	SDL_DestroyMutex(gpu->lock);
	free(gpu);
}

const char* aeron_bcn_gpu_name(const AeronBcnGpu* gpu) {
	return SDL_GetStringProperty(SDL_GetGPUDeviceProperties(gpu->gpu.device), SDL_PROP_GPU_DEVICE_NAME_STRING,
								 "unknown");
}

/* When no batch is free, this waits for one if `wait` is set, and returns NULL
 * otherwise. */
static Batch* take_batch(AeronBcnGpu* gpu, bool wait) {
	Batch* found = NULL;
	SDL_LockMutex(gpu->lock);
	for (;;) {
		for (int i = 0; i < BATCHES && !found; ++i)
			if (!gpu->batches[i].taken)
				found = &gpu->batches[i];
		if (found || !wait)
			break;
		SDL_WaitCondition(gpu->freed, gpu->lock);
	}
	if (found)
		found->taken = true;
	SDL_UnlockMutex(gpu->lock);
	return found;
}

/* On failure, the fence of the batch is NULL. finish_batch must still be called,
 * to free the batch. */
static bool start_batch(AeronBcnGpu* gpu, Batch* b, FillBlocks fill, const void* context, size_t first,
						uint32_t count) {
	const uint32_t source_bytes = count * CODECS[gpu->codec].block_bytes;
	b->first = first;
	b->count = count;
	b->fence = NULL;
	void* mapped = SDL_MapGPUTransferBuffer(gpu->gpu.device, b->upload, false);
	if (!mapped)
		return false;
	fill(context, first, count, mapped, b->places);
	SDL_UnmapGPUTransferBuffer(gpu->gpu.device, b->upload);

	SDL_GPUCommandBuffer* commands = SDL_AcquireGPUCommandBuffer(gpu->gpu.device);
	if (!commands)
		return false;
	SDL_GPUCopyPass* copy = SDL_BeginGPUCopyPass(commands);
	SDL_UploadToGPUBuffer(copy, &(SDL_GPUTransferBufferLocation) { b->upload, 0 },
						  &(SDL_GPUBufferRegion) { b->source, 0, source_bytes }, false);
	SDL_EndGPUCopyPass(copy);
	const Params params = { .block_count = count };
	compute_gpu_dispatch(commands, gpu->pipeline, &b->source, 1, b->encoded, &params, sizeof params,
						 (count + GROUP_BLOCKS - 1) / GROUP_BLOCKS, 1, 1);
	copy = SDL_BeginGPUCopyPass(commands);
	SDL_DownloadFromGPUBuffer(copy, &(SDL_GPUBufferRegion) { b->encoded, 0, count * OUT_BYTES },
							  &(SDL_GPUTransferBufferLocation) { b->download, 0 });
	SDL_EndGPUCopyPass(copy);
	b->fence = compute_gpu_submit(commands);
	return b->fence != NULL;
}

/* Waits for the batch, copies its blocks and frees it. `out` points to the first
 * block of the whole image, not of the batch. */
static bool finish_batch(AeronBcnGpu* gpu, Batch* b, uint8_t* out) {
	bool ok = compute_gpu_wait(&gpu->gpu, b->fence);
	b->fence = NULL;
	const uint8_t* mapped = ok ? SDL_MapGPUTransferBuffer(gpu->gpu.device, b->download, false) : NULL;
	ok = mapped != NULL;
	if (ok) {
		uint8_t* to = out + b->first * OUT_BYTES;
		if (b->places)
			for (uint32_t i = 0; i < b->count; ++i)
				memcpy(to + (size_t)i * OUT_BYTES, mapped + (size_t)b->places[i] * OUT_BYTES, OUT_BYTES);
		else
			memcpy(to, mapped, (size_t)b->count * OUT_BYTES);
		SDL_UnmapGPUTransferBuffer(gpu->gpu.device, b->download);
	}
	SDL_LockMutex(gpu->lock);
	b->taken = false;
	SDL_SignalCondition(gpu->freed);
	SDL_UnlockMutex(gpu->lock);
	return ok;
}

static bool encode(AeronBcnGpu* gpu, FillBlocks fill, const void* context, size_t count, uint8_t* out) {
	/* This queue holds the batches that this call has on the GPU. The oldest
	 * one is at `head`. */
	Batch* running[BATCHES];
	int head = 0, running_count = 0;
	size_t next = 0;
	bool ok = true;
	while ((ok && next < count) || running_count) {
		if (ok && next < count) {
			/* Only wait for a free batch when this call has none. Otherwise,
			 * threads that each have some batches could wait for each other
			 * forever. */
			Batch* b = take_batch(gpu, running_count == 0);
			if (b) {
				const size_t left = count - next;
				const uint32_t size = left < BATCH_BLOCKS ? (uint32_t)left : BATCH_BLOCKS;
				ok = start_batch(gpu, b, fill, context, next, size);
				next += size;
				running[(head + running_count++) % BATCHES] = b;
				continue;
			}
		}
		Batch* oldest = running[head];
		head = (head + 1) % BATCHES;
		--running_count;
		ok = finish_batch(gpu, oldest, out) && ok;
	}
	return ok;
}

static bool is_opaque(const uint8_t* block) {
	uint8_t alpha = 255;
	for (int i = 0; i < 16; ++i)
		alpha &= block[i * 4 + 3];
	return alpha == 255;
}

/* Puts the opaque blocks at the start of the batch and the blocks with alpha at
 * its end. The shader encodes the two kinds with different code. The GPU runs
 * blocks in groups, and a group with both kinds runs both codes for all of its
 * blocks, which can take twice as long. */
static void fill_bc7(const void* context, size_t first, uint32_t count, void* out, uint16_t* places) {
	const uint8_t* block = (const uint8_t*)context + first * 64u;
	uint32_t opaque = 0, alpha = count;
	for (uint32_t i = 0; i < count; ++i, block += 64) {
		const uint32_t place = is_opaque(block) ? opaque++ : --alpha;
		places[i] = (uint16_t)place;
		memcpy((uint8_t*)out + (size_t)place * 64u, block, 64);
	}
}

bool aeron_bcn_gpu_encode_bc7(AeronBcnGpu* gpu, const uint8_t* blocks, size_t count, uint8_t* out) {
	if (gpu->codec != BCN_GPU_BC7)
		return SDL_SetError("this GPU encoder isn't for BC7");
	return encode(gpu, fill_bc7, blocks, count, out);
}

typedef struct HalfImage {
	const float* rgb;
	int w, h, jobs;
} HalfImage;

typedef struct HalfTask {
	const HalfImage* image;
	size_t first;
	uint32_t count;
	uint16_t* out;
} HalfTask;

static void half_task(void* context, int index) {
	const HalfTask* t = context;
	const uint32_t from = (uint32_t)index * BC6H_TASK_BLOCKS;
	const uint32_t count = t->count - from < BC6H_TASK_BLOCKS ? t->count - from : BC6H_TASK_BLOCKS;
	bc6h_codec_half_blocks(t->out + (size_t)from * BC6H_HALF_BLOCK, t->image->rgb, t->image->w, t->image->h,
						   t->first + from, count);
}

static void fill_bc6h(const void* context, size_t first, uint32_t count, void* out, uint16_t* places) {
	(void)places;
	HalfTask task = { context, first, count, out };
	envmap_parallel_for((int)((count + BC6H_TASK_BLOCKS - 1) / BC6H_TASK_BLOCKS), task.image->jobs, half_task,
						&task);
}

bool aeron_bcn_gpu_encode_bc6h_image(AeronBcnGpu* gpu, const float* rgb, int w, int h, int jobs,
									 uint8_t* out) {
	if (gpu->codec != BCN_GPU_BC6H)
		return SDL_SetError("this GPU encoder isn't for BC6H");
	if (w < 1 || h < 1)
		return SDL_SetError("the image is empty");
	const HalfImage image = { rgb, w, h, jobs };
	return encode(gpu, fill_bc6h, &image, bc6h_codec_image_size(w, h) / OUT_BYTES, out);
}

/* Holds the generated image of aeron_bcn_gpu_measure_speed. */
typedef struct SpeedImage {
	/* For BC7, has blocks of 16 RGBA8 pixels. This is also an image that is 4
	 * pixels wide, which is how bc7_codec gets it. */
	uint8_t* blocks;
	float* rgb; /* for BC6H, has SPEED_SIZE x SPEED_SIZE RGB pixels */
	uint8_t* encoded;
} SpeedImage;

/* Returns a pseudo-random number from 0 to 255. */
static uint32_t next_noise(uint32_t* state) {
	*state = *state * 1664525u + 1013904223u;
	return *state >> 24;
}

/* Draws a gradient with some noise in each block. The noise also makes every
 * block different, because bc7_codec only encodes repeated blocks once. Every
 * other block has alpha. */
static void draw_blocks(uint8_t* out) {
	uint32_t noise = 1;
	for (uint32_t i = 0; i < BATCH_BLOCKS * 16u; ++i, out += 4) {
		const uint32_t block = i / 16u, x = i % 4u, y = i / 4u % 4u;
		out[0] = (uint8_t)(block % 160u + x * 8u + next_noise(&noise) / 16u);
		out[1] = (uint8_t)(block / 160u % 160u + y * 8u + next_noise(&noise) / 16u);
		out[2] = (uint8_t)(block % 90u + (x + y) * 6u + next_noise(&noise) / 16u);
		out[3] = block % 2u ? (uint8_t)(block % 200u + x * 9u + y * 5u) : 255;
	}
}

static void draw_rgb(float* out) {
	uint32_t noise = 1;
	for (uint32_t y = 0; y < SPEED_SIZE; ++y)
		for (uint32_t x = 0; x < SPEED_SIZE; ++x, out += 3) {
			out[0] = (float)x / 256.0f + (float)next_noise(&noise) / 1024.0f;
			out[1] = (float)y / 256.0f + (float)next_noise(&noise) / 1024.0f;
			out[2] = (float)(x + y) / 1024.0f + (float)next_noise(&noise) / 1024.0f;
		}
}

/* Encodes one row of blocks, like the CPU encode of environment_bake. */
static void encode_bc6h_row(void* context, int row) {
	const SpeedImage* image = context;
	const size_t row_bytes = SPEED_SIZE / 4 * OUT_BYTES;
	bc6h_codec_encode_image_serial(image->encoded + (size_t)row * row_bytes, row_bytes,
								   image->rgb + (size_t)row * 4u * SPEED_SIZE * 3u, SPEED_SIZE, 4,
								   BC6H_QUALITY_MED);
}

static bool encode_speed_image(AeronBcnGpu* gpu, const SpeedImage* image, bool on_gpu, int jobs) {
	if (gpu->codec == BCN_GPU_BC7) {
		if (on_gpu)
			return aeron_bcn_gpu_encode_bc7(gpu, image->blocks, BATCH_BLOCKS, image->encoded);
		const size_t bytes = (size_t)BATCH_BLOCKS * OUT_BYTES;
		bc7_codec_clear_cache();
		const bool ok = bc7_codec_encode_image(image->encoded, bytes, image->blocks, 4, BATCH_BLOCKS * 4,
											   BC7_QUALITY_MED) == bytes;
		bc7_codec_clear_cache();
		return ok || SDL_SetError("the CPU can't encode the test image");
	}
	if (on_gpu)
		return aeron_bcn_gpu_encode_bc6h_image(gpu, image->rgb, SPEED_SIZE, SPEED_SIZE, jobs, image->encoded);
	envmap_parallel_for(SPEED_SIZE / 4, jobs, encode_bc6h_row, (void*)image);
	return true;
}

/* Encodes the image several times, and sets `speed` from the fastest run. A
 * processor that was idle needs some time to reach its full speed, and the first
 * GPU run is always slow, so this makes at least two runs. */
static bool measure_encoder(AeronBcnGpu* gpu, const SpeedImage* image, bool on_gpu, int jobs, double* speed) {
	const uint64_t start = SDL_GetTicksNS();
	uint64_t now = start, best = UINT64_MAX;
	for (int runs = 0; runs < 2 || now - start < SDL_MS_TO_NS(SPEED_MS); ++runs) {
		const uint64_t run_start = now;
		if (!encode_speed_image(gpu, image, on_gpu, jobs))
			return false;
		now = SDL_GetTicksNS();
		if (now - run_start < best)
			best = now - run_start;
	}
	/* Pixels per microsecond are the same as millions of pixels per second. */
	*speed = (double)SPEED_SIZE * SPEED_SIZE * 1000.0 / (double)(best ? best : 1);
	return true;
}

bool aeron_bcn_gpu_measure_speed(AeronBcnGpu* gpu, int jobs, BcnGpuSpeed* out) {
	const bool bc7 = gpu->codec == BCN_GPU_BC7;
	SpeedImage image = {
		.blocks = bc7 ? malloc((size_t)BATCH_BLOCKS * 64u) : NULL,
		.rgb = bc7 ? NULL : malloc((size_t)SPEED_SIZE * SPEED_SIZE * 3u * sizeof(float)),
		.encoded = malloc((size_t)BATCH_BLOCKS * OUT_BYTES),
	};
	bool ok = image.encoded && (image.blocks || image.rgb);
	if (!ok)
		SDL_OutOfMemory();
	else if (bc7) {
		bc7_codec_init();
		draw_blocks(image.blocks);
	} else {
		bc6h_codec_init();
		draw_rgb(image.rgb);
	}
	ok = ok && measure_encoder(gpu, &image, true, jobs, &out->gpu) &&
		 measure_encoder(gpu, &image, false, jobs, &out->cpu);
	free(image.blocks);
	free(image.rgb);
	free(image.encoded);
	return ok;
}
