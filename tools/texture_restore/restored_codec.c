/*
 * The codec goes through the texels from left to right and from top to bottom.
 * For each texel, it does this for green, then red, then blue:
 *
 * 1. It predicts the restored value with a weighted sum of up to 18
 *    differences: 8 with the texels around it in the 8-bit texture, 4 with the
 *    restored texels before it, and 3 for each finished channel of this texel.
 * 2. It divides the error of the prediction by a step, and stores it with a
 *    range coder. The step is 1 where the restored texels before this one are
 *    smooth, and up to 7 where they are busy. The range coder uses statistics
 *    from earlier errors that had the same step and similar errors around them
 *    (Context).
 * 3. It adjusts the weights to the error, so that the prediction adapts to the
 *    texture (normalized least mean squares).
 *
 * The encoder and the decoder both run code_texture. They must compute exactly
 * the same values on every computer, because one difference makes all the
 * texels after it wrong. So the code only uses integers, and no signed
 * operation can overflow, even when the data is damaged.
 */

#include "restored_codec.h"

#include <stdlib.h>
#include <string.h>

#define CHANNELS 3
/* The prediction only uses 18 taps, so the last 2 stay 0. */
#define AROUND 8
#define BEFORE 4
#define TAPS (AROUND + BEFORE + 4 + 4)
/* The weights are fixed-point numbers, and this value means 1. */
#define WEIGHT_ONE (1 << 20)
/* Limits the predicted change, in 1/256 levels, so that the code after it can't
 * overflow. */
#define PREDICTION_MAX (1 << 20)
/* A higher rate makes the weights adapt faster. */
#define ADAPT_RATE 393

/* Errors from -12 to 12 have their own symbol. The last symbol means
 * a larger error, which follows as 9 bits. */
#define SMALL_ERROR 12
#define SYMBOLS (2 * SMALL_ERROR + 2)
#define LARGE_ERROR (SYMBOLS - 1)
#define LARGE_BITS 9
#define LARGE_BIAS 256
#define COUNT_STEP 24
#define COUNT_MAX 16384
#define CONTEXTS 14
#define ACTIVITY_MAX 512
#define STEPS 4

static const int kSteps[STEPS] = { 1, 3, 5, 7 };
/* A texel uses the first step whose limit is at least the total difference
 * between the restored texels before it. The last step has no limit. */
static const int kStepLimits[STEPS - 1] = { 4, 24, 70 };
/* Green comes first, then red, then blue. */
static const int kOrder[CHANNELS] = { 1, 0, 2 };

/* ---- Run the range coder -------------------------------------------------- */

/* Holds the state of D. Subbotin's carryless range coder. */
typedef struct Coder {
	uint32_t low, range, code;
	bool decoding;
	const uint8_t *in, *in_end; /* the decoder still has to read these bytes */
	uint8_t* out;               /* the encoder writes here */
	size_t size, capacity;
} Coder;

#define TOP (1u << 24)
#define BOTTOM (1u << 16)

static uint32_t next_byte(Coder* c) { return c->in < c->in_end ? *c->in++ : 0; }

/* Writes the finished bytes, or reads the next ones. This is at most 4 bytes. */
static void normalize(Coder* c) {
	for (;;) {
		if ((c->low ^ (c->low + c->range)) >= TOP) {
			if (c->range >= BOTTOM)
				return;
			c->range = (0u - c->low) & (BOTTOM - 1);
		}
		if (c->decoding)
			c->code = c->code << 8 | next_byte(c);
		else
			c->out[c->size++] = (uint8_t)(c->low >> 24);
		c->low <<= 8;
		c->range <<= 8;
	}
}

/* Returns where the decoder is in a range split into `total` parts. */
static uint32_t decode_position(Coder* c, uint32_t total) {
	const uint32_t position = (c->code - c->low) / c->range;
	return position < total ? position : total - 1; /* only damaged data goes past the end */
}

/* ---- Code the errors ------------------------------------------------------ */

/* Counts how often each symbol came, for texels with the same step and similar
 * errors around them. The symbols 0, 1, 2, 3, 4... mean the errors 0, 1, -1, 2,
 * -2... */
typedef struct Context {
	uint16_t counts[SYMBOLS];
	uint16_t total;
} Context;

typedef struct Model {
	Context contexts[CHANNELS][STEPS][CONTEXTS];
	int32_t weights[CHANNELS][TAPS];
	/* Gives the context for a step and a sum of the errors around. */
	uint8_t context_of[STEPS][ACTIVITY_MAX];
} Model;

static int symbol_of(int error) { return error > 0 ? 2 * error - 1 : -2 * error; }

static int error_of(int symbol) { return symbol & 1 ? (symbol + 1) / 2 : -(symbol / 2); }

static void count_symbol(Context* x, int symbol) {
	x->counts[symbol] = (uint16_t)(x->counts[symbol] + COUNT_STEP);
	x->total += COUNT_STEP;
	if (x->total <= COUNT_MAX)
		return;
	x->total = 0;
	for (int i = 0; i < SYMBOLS; ++i) {
		x->counts[i] = (uint16_t)((x->counts[i] + 1) / 2);
		x->total = (uint16_t)(x->total + x->counts[i]);
	}
}

/* Encodes `error`, from -255 to 255, or decodes one. Returns the error. */
static int code_error(Coder* c, Context* x, int error) {
	int symbol = 0;
	uint32_t start = 0;
	c->range /= x->total;
	if (c->decoding) {
		const uint32_t position = decode_position(c, x->total);
		while (start + x->counts[symbol] <= position)
			start += x->counts[symbol++];
	} else {
		symbol = abs(error) <= SMALL_ERROR ? symbol_of(error) : LARGE_ERROR;
		for (int i = 0; i < symbol; ++i)
			start += x->counts[i];
	}
	c->low += start * c->range;
	c->range *= x->counts[symbol];
	normalize(c);
	count_symbol(x, symbol);
	if (symbol != LARGE_ERROR)
		return c->decoding ? error_of(symbol) : error;

	c->range >>= LARGE_BITS;
	const uint32_t value =
		c->decoding ? decode_position(c, 1u << LARGE_BITS) : (uint32_t)(error + LARGE_BIAS);
	c->low += value * c->range;
	normalize(c);
	return (int)value - LARGE_BIAS;
}

/* ---- Code the texels ------------------------------------------------------ */

static void init_model(Model* m) {
	/* The symbol counts start from these rows. The first row is for contexts
	   with small errors around, and the last one for large errors. */
	static const uint8_t counts[4][SYMBOLS] = {
		{ 200, 20, 20, 4, 4, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 },
		{ 90, 40, 40, 14, 14, 6, 6, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 },
		{ 40, 32, 32, 20, 20, 12, 12, 8, 8, 5, 5, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 },
		{ 20, 18, 18, 16, 16, 13, 13, 10, 10, 8, 8, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 2, 2, 1, 1, 3 },
	};
	static const uint8_t counts_of[CONTEXTS] = { 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3 };
	/* A context takes the sums of the errors around up to its limit. The last
	   context has no limit. */
	static const uint8_t limits[CONTEXTS - 1] = { 0, 1, 2, 3, 4, 6, 8, 11, 15, 21, 30, 44, 70 };
	memset(m, 0, sizeof *m);
	for (int c = 0; c < CHANNELS; ++c) {
		for (int i = 0; i < STEPS * CONTEXTS; ++i) {
			Context* x = &m->contexts[c][i / CONTEXTS][i % CONTEXTS];
			for (int s = 0; s < SYMBOLS; ++s) {
				x->counts[s] = counts[counts_of[i % CONTEXTS]][s];
				x->total = (uint16_t)(x->total + x->counts[s]);
			}
		}
		/* At first, the prediction mostly copies the restored texels to the
		   left and above. */
		int32_t* before = &m->weights[c][AROUND];
		before[0] = before[1] = WEIGHT_ONE * 7 / 20;
		before[2] = -WEIGHT_ONE / 10;
		before[3] = WEIGHT_ONE / 10;
	}
	for (int s = 0; s < STEPS; ++s)
		for (int a = 0; a < ACTIVITY_MAX; ++a) {
			int i = 0;
			while (i < CONTEXTS - 1 && (a + kSteps[s] / 2) / kSteps[s] > limits[i])
				++i;
			m->context_of[s][a] = (uint8_t)i;
		}
}

static int clamp(int value, int low, int high) { return value < low ? low : value > high ? high : value; }

/* Divides and rounds to the nearest. */
static int divide(int value, int by) {
	return value >= 0 ? (value + by / 2) / by : -((-value + by / 2) / by);
}

/* Returns which step a texel uses, from the restored texels before it. */
static int step_of(const uint8_t* left, const uint8_t* above, const uint8_t* above_left,
				   const uint8_t* above_right, const uint8_t* left2, const uint8_t* above2) {
	int change = 0;
	for (int c = 0; c < CHANNELS; ++c)
		change += abs(left[c] - above_left[c]) + abs(above[c] - above_left[c]) +
				  abs(above_right[c] - above[c]) + abs(left[c] - left2[c]) + abs(above[c] - above2[c]);
	int step = 0;
	while (step < STEPS - 1 && change > kStepLimits[step])
		++step;
	return step;
}

/* Makes room for the bytes of one texel. */
static bool reserve(Coder* c) {
	/* Each channel normalizes at most twice, and each time writes at most 4
	   bytes. */
	const size_t needed = c->size + CHANNELS * 2 * 4;
	if (c->decoding || needed <= c->capacity)
		return true;
	const size_t capacity = c->capacity * 2 + 4096;
	uint8_t* out = realloc(c->out, capacity);
	if (!out)
		return false;
	c->out = out;
	c->capacity = capacity;
	return true;
}

/* Encodes or decodes a texture. When encoding, `restored` holds the colors to
 * store, and the function replaces them with the ones that a decoder gets. */
static bool code_texture(Coder* coder, const uint8_t* decoded, uint8_t* restored, uint32_t width,
						 uint32_t height) {
	static const int16_t no_error[CHANNELS] = { 0 };
	Model* m = malloc(sizeof *m);
	/* Keep the errors of the last two rows. */
	int16_t* rows = calloc((size_t)width * 2, sizeof(int16_t) * CHANNELS);
	bool ok = m && rows;
	if (ok)
		init_model(m);
	const size_t stride = (size_t)width * 4;
	for (uint32_t y = 0; ok && y < height; ++y) {
		int16_t* row = rows + (size_t)(y & 1) * width * CHANNELS;
		const int16_t* row_above = rows + (size_t)(~y & 1) * width * CHANNELS;
		const ptrdiff_t up = y ? -(ptrdiff_t)stride : 0;
		const ptrdiff_t down = y + 1 < height ? (ptrdiff_t)stride : 0;
		for (uint32_t x = 0; x < width; ++x) {
			if (!(ok = reserve(coder)))
				break;
			const bool last = x + 1 == width;
			const uint8_t* d = decoded + y * stride + (size_t)x * 4;
			uint8_t* r = restored + y * stride + (size_t)x * 4;
			const ptrdiff_t west = x ? -4 : 0, east = last ? 0 : 4;
			const uint8_t* const around[AROUND] = { d + up + west, d + up,         d + up + east,
													d + west,      d + east,       d + down + west,
													d + down,      d + down + east };
			/* Find the restored texels before this one. At the edges, the
			   nearest one replaces a missing one. The first texel has none, and
			   uses the 8-bit texel. */
			const uint8_t* left = x ? r - 4 : y ? r + up : d;
			const uint8_t* above = y ? r + up : left;
			const uint8_t* above_left = x && y ? r + up - 4 : above;
			const uint8_t* above_right = y && !last ? r + up + 4 : above;
			const uint8_t* left2 = x > 1 ? r - 8 : left;
			const uint8_t* above2 = y > 1 ? r + 2 * up : above;
			int16_t* e = row + (size_t)x * CHANNELS;
			const int16_t* e_above = y ? row_above + (size_t)x * CHANNELS : no_error;
			const int16_t* e_left = x ? e - CHANNELS : e_above;
			const int16_t* e_above_left = x && y ? e_above - CHANNELS : e_above;
			const int16_t* e_above_right = y && !last ? e_above + CHANNELS : e_above;
			const int step = step_of(left, above, above_left, above_right, left2, above2);
			int done_errors = 0;
			r[3] = d[3];
			for (int o = 0; o < CHANNELS; ++o) {
				const int c = kOrder[o];
				const int base = d[c];
				/* Channels that aren't done yet leave zeros at the end. */
				int32_t v[TAPS] = { 0 };
				for (int i = 0; i < AROUND; ++i)
					v[i] = around[i][c] - base;
				v[AROUND + 0] = left[c] - base;
				v[AROUND + 1] = above[c] - base;
				v[AROUND + 2] = above_left[c] - base;
				v[AROUND + 3] = above_right[c] - base;
				for (int k = 0; k < o; ++k) {
					const int other = kOrder[k];
					int32_t* tap = &v[AROUND + BEFORE + 3 * k];
					tap[0] = r[other] - d[other];
					tap[1] = r[other] - left[other];
					tap[2] = r[other] - above[other];
				}
				int32_t* w = m->weights[c];
				int64_t sum = 0;
				int32_t energy = 64;
				for (int i = 0; i < TAPS; ++i) {
					sum += (int64_t)w[i] * v[i];
					energy += v[i] * v[i];
				}
				/* Predict the change from the 8-bit value, in 1/256 levels. */
				int64_t change = sum / (WEIGHT_ONE / 256);
				change = change < -PREDICTION_MAX  ? -PREDICTION_MAX
						 : change > PREDICTION_MAX ? PREDICTION_MAX
												   : change;
				const int predicted = clamp(base + divide((int)change, 256), 0, 255);

				int errors = 2 * abs(e_left[c]) + 2 * abs(e_above[c]) + abs(e_above_left[c]) +
							 abs(e_above_right[c]) + done_errors;
				errors = errors < ACTIVITY_MAX ? errors : ACTIVITY_MAX - 1;
				Context* context = &m->contexts[c][step][m->context_of[step][errors]];
				const int error =
					code_error(coder, context, coder->decoding ? 0 : divide(r[c] - predicted, kSteps[step])) *
					kSteps[step];
				r[c] = (uint8_t)clamp(predicted + error, 0, 255);
				e[c] = (int16_t)error;
				done_errors += 2 * abs(error);

				const int32_t adapt = ((r[c] - base) * 256 - (int32_t)change) * ADAPT_RATE / energy;
				/* Unsigned additions wrap around instead of overflowing. */
				for (int i = 0; i < TAPS; ++i)
					w[i] = (int32_t)((uint32_t)w[i] + (uint32_t)(adapt * v[i]));
			}
		}
	}
	free(rows);
	free(m);
	return ok;
}

uint8_t* aeron_restored_encode(const uint8_t* decoded, uint8_t* restored, uint32_t width, uint32_t height,
							   size_t* size) {
	Coder c = { .range = UINT32_MAX, .capacity = (size_t)width * height / 4 + 64 };
	*size = 0;
	c.out = malloc(c.capacity);
	if (!c.out || !code_texture(&c, decoded, restored, width, height)) {
		free(c.out);
		return NULL;
	}
	/* The decoder reads 4 bytes ahead, so write the last ones out. */
	uint8_t* out = realloc(c.out, c.size + 4);
	if (!out) {
		free(c.out);
		return NULL;
	}
	for (int i = 0; i < 4; ++i) {
		out[c.size++] = (uint8_t)(c.low >> 24);
		c.low <<= 8;
	}
	*size = c.size;
	return out;
}

bool aeron_restored_decode(const uint8_t* decoded, uint8_t* restored, uint32_t width, uint32_t height,
						   const uint8_t* data, size_t size) {
	Coder c = { .range = UINT32_MAX, .decoding = true, .in = data, .in_end = data + size };
	for (int i = 0; i < 4; ++i)
		c.code = c.code << 8 | next_byte(&c);
	return code_texture(&c, decoded, restored, width, height);
}
