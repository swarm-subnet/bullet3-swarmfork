#ifndef SWARM_GROUND_H
#define SWARM_GROUND_H

// ER_SWARM_THERMAL ground structure (thermalGround on changeVisualShape): heat detail a ground photograph is too coarse
// to hold, drawn where the ray meets the ground. Patches and tufts are value noise summed in octaves from kCoarsestM
// down to the finest size asked for, each octave turned against the one before so no lattice lines up; rows are a
// soft stripe across a direction that wanders a little, as mown or raked swaths do. It is anchored to the world, so it
// holds still as the camera moves and runs on across tile edges; and each octave fades out as the pixel's own
// footprint on the ground reaches its size, so what a pixel cannot resolve averages away instead of shimmering.
// Integer hashes and plain arithmetic only, so every validator draws the same ground whatever the thread count.

#include <math.h>

#include "../../../TinyRenderer/TinyRenderer.h"
#include "SwarmGrain.h"

namespace SwarmGround
{
// The coarsest size the structure draws: patches larger than this come from the ground photograph, read nearly a
// metre wide, and from the rows.
const float kCoarsestM = 0.25f;
const int kMaxOctaves = 8;
// Variance of one octave of value noise: uniform lattice values in [-1, 1] (1/3), times the squared mean of the two
// quintic weights' squares on each axis, (E[f^2 + (1 - f)^2])^2 = 0.78355^2.
const float kValueVariance = 0.204650f;
// Root mean square of the soft stripe t (1.5 - 0.5 t^2) over a triangle wave t in [-1, 1].
const float kRowRms = 0.696932f;
// Each octave turned 37 degrees against the one before.
const float kTurnCos = 0.79863551f;
const float kTurnSin = 0.60181502f;
// Rows wander across by up to this many spacings, over a stretch this many spacings long.
const float kRowWander = 1.5f;
const float kRowWanderLength = 6.0f;
// A pixel's footprint never counts as longer than this many times its width, however low the ray grazes.
const float kGrazeLimit = 5.0f;

// Sine and cosine of an angle in degrees by a fixed series in double precision, so the rows lie the same on every
// machine whatever its maths library: the angle brought into [-180, 180), then Taylor terms to the 21st power.
inline void sineCosine(double degrees, double& sine, double& cosine)
{
	const double x = (degrees - 360.0 * floor((degrees + 180.0) / 360.0)) * 0.017453292519943295;
	const double x2 = x * x;
	double s = 0.0, c = 0.0, term = x;
	for (int n = 1; n <= 21; n += 2)
	{
		s += term;
		term *= -x2 / (double)((n + 1) * (n + 2));
	}
	term = 1.0;
	for (int n = 0; n <= 20; n += 2)
	{
		c += term;
		term *= -x2 / (double)((n + 1) * (n + 2));
	}
	sine = s;
	cosine = c;
}

// Sets a surface's ground structure from its numbers: degrees of the structure's root mean square in a full sun, the
// share of that left with no sun, the amplitude kept from one octave to the next, the finest size drawn in metres, the
// share of the variance in rows, the rows' spacing in metres and direction in degrees, and the seed. A zero amplitude
// switches it off, the default.
inline void prepare(const float numbers[8], TinyRenderThermal& thermal)
{
	thermal.m_groundAmplitude = numbers[0] > 0.0f ? numbers[0] : 0.0f;
	thermal.m_groundShade = numbers[1];
	thermal.m_groundPersistence = numbers[2];
	thermal.m_groundFinest = numbers[3];
	thermal.m_groundRowSpacing = numbers[5];
	double sine, cosine;
	sineCosine((double)numbers[6], sine, cosine);
	// Stripes run along the direction, so the across axis is the direction turned a quarter.
	thermal.m_groundAcross[0] = (float)-sine;
	thermal.m_groundAcross[1] = (float)cosine;
	thermal.m_groundSeed = (unsigned int)numbers[7];
	int octaves = 0;
	float cell = kCoarsestM, sum = 0.0f, weight = 1.0f;
	while (octaves < kMaxOctaves && cell >= thermal.m_groundFinest)
	{
		sum += weight * weight;
		weight *= thermal.m_groundPersistence;
		cell *= 0.5f;
		octaves++;
	}
	thermal.m_groundOctaves = octaves;
	thermal.m_groundNorm = sum > 0.0f ? 1.0f / sqrtf(kValueVariance * sum) : 0.0f;
	thermal.m_groundPatchShare = sqrtf(1.0f - numbers[4]);
	thermal.m_groundRowShare = sqrtf(numbers[4]);
}

// A lattice value in [-1, 1] at (x, y) for one seed.
inline float lattice(unsigned int seed, int x, int y)
{
	const unsigned int h = SwarmGrain::mix32(seed ^ ((unsigned int)x * 0x8da6b343u + (unsigned int)y * 0xd8163841u));
	return (float)(h >> 8) * (2.0f / 16777216.0f) - 1.0f;
}

// The quintic fade between lattice points, flat at both ends so the octave has no creases.
inline float fade(float t)
{
	return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

// The largest whole number not above x, for |x| below 2^31; the eight-lane version below takes the same steps.
inline float floorCell(float x)
{
	const float f = (float)(int)x;
	return x < f ? f - 1.0f : f;
}

// Value noise at (x, y), in lattice cells.
inline float value(unsigned int seed, float x, float y)
{
	const float fx = floorCell(x), fy = floorCell(y);
	const int ix = (int)fx, iy = (int)fy;
	const float u = fade(x - fx), v = fade(y - fy);
	const float a = lattice(seed, ix, iy), b = lattice(seed, ix + 1, iy);
	const float c = lattice(seed, ix, iy + 1), d = lattice(seed, ix + 1, iy + 1);
	const float bottom = a + (b - a) * u, top = c + (d - c) * u;
	return bottom + (top - bottom) * v;
}

// How much of a feature `size` wide a pixel `footprint` wide keeps: all of it from twice the footprint up, none at the
// footprint or below, linear between.
inline float kept(float size, float footprint)
{
	const float r = size / footprint - 1.0f;
	return r < 0.0f ? 0.0f : (r > 1.0f ? 1.0f : r);
}

// The width on the ground, metres, a pixel spanning `spread` radians covers at `distance` metres along a ray meeting
// the ground at cosine `facing` to its normal.
inline float footprint(float spread, float distance, float facing)
{
	const float limit = 1.0f / kGrazeLimit;
	facing = facing < 0.0f ? -facing : facing;
	return spread * distance / (facing > limit ? facing : limit);
}

// The soft stripe of the rows at across-position u, in spacings: a triangle wave rounded at its peaks.
inline float stripe(float u)
{
	float t = u - floorCell(u) - 0.5f;
	t = 4.0f * (t < 0.0f ? -t : t) - 1.0f;
	return t * (1.5f - 0.5f * t * t);
}

// The structure at horizontal world point (x, y), metres, as a pixel `width` metres wide on the ground sees it: about
// unit root mean square where every part is resolved, less as the pixel averages the finer parts away. An octave the
// pixel keeps none of adds nothing, and nor does any finer one, so the sum stops there.
inline float structure(const TinyRenderThermal& thermal, float x, float y, float width)
{
	float sum = 0.0f, weight = 1.0f, cell = kCoarsestM, px = x, py = y;
	for (int k = 0; k < thermal.m_groundOctaves; k++)
	{
		const float share = kept(cell, width);
		if (!(share > 0.0f))
			break;
		sum += weight * share * value(thermal.m_groundSeed + 0x9e3779b9u * (unsigned int)k, px / cell, py / cell);
		const float turned = px * kTurnCos - py * kTurnSin;
		py = px * kTurnSin + py * kTurnCos;
		px = turned;
		weight *= thermal.m_groundPersistence;
		cell *= 0.5f;
	}
	float out = thermal.m_groundPatchShare * sum * thermal.m_groundNorm;
	const float spacing = thermal.m_groundRowSpacing;
	if (thermal.m_groundRowShare > 0.0f)
	{
		const float share = kept(spacing, width);
		if (share > 0.0f)
		{
			const float reach = spacing * kRowWanderLength;
			const float wander = kRowWander * value(thermal.m_groundSeed ^ 0x5bd1e995u, x / reach, y / reach);
			const float u = (x * thermal.m_groundAcross[0] + y * thermal.m_groundAcross[1]) / spacing + wander;
			out += thermal.m_groundRowShare * share * stripe(u) * (1.0f / kRowRms);
		}
	}
	return out;
}

#if defined(__AVX2__)
typedef float Lanes8 __attribute__((vector_size(32)));
typedef int Ints8 __attribute__((vector_size(32)));
typedef unsigned int Words8 __attribute__((vector_size(32)));

// floorCell on eight lanes.
inline Lanes8 floorCell8(Lanes8 x)
{
	const Lanes8 f = __builtin_convertvector(__builtin_convertvector(x, Ints8), Lanes8);
	return f - __builtin_convertvector(-(Ints8)(x < f), Lanes8);
}

// fade on eight lanes.
inline Lanes8 fade8(Lanes8 t)
{
	return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

// lattice on eight lanes; below 2^24, so the signed conversion gives the same float as the unsigned one.
inline Lanes8 lattice8(unsigned int seed, Ints8 x, Ints8 y)
{
	const Words8 h = SwarmGrain::mix32(seed ^ ((Words8)x * 0x8da6b343u + (Words8)y * 0xd8163841u));
	return __builtin_convertvector((Ints8)(h >> 8), Lanes8) * (2.0f / 16777216.0f) - 1.0f;
}

// value on eight lanes.
inline Lanes8 value8(unsigned int seed, Lanes8 x, Lanes8 y)
{
	const Lanes8 fx = floorCell8(x), fy = floorCell8(y);
	const Ints8 ix = __builtin_convertvector(fx, Ints8), iy = __builtin_convertvector(fy, Ints8);
	const Lanes8 u = fade8(x - fx), v = fade8(y - fy);
	const Lanes8 a = lattice8(seed, ix, iy), b = lattice8(seed, ix + 1, iy);
	const Lanes8 c = lattice8(seed, ix, iy + 1), d = lattice8(seed, ix + 1, iy + 1);
	const Lanes8 bottom = a + (b - a) * u, top = c + (d - c) * u;
	return bottom + (top - bottom) * v;
}

// kept on eight lanes, the size the same on all of them.
inline Lanes8 kept8(float size, Lanes8 footprint)
{
	const Lanes8 zero = {0, 0, 0, 0, 0, 0, 0, 0}, one = zero + 1.0f;
	Lanes8 r = size / footprint - 1.0f;
	r = (Lanes8)((Ints8)r & ~(Ints8)(r < 0.0f));
	return (Lanes8)(((Ints8)one & (Ints8)(r > 1.0f)) | ((Ints8)r & ~(Ints8)(r > 1.0f)));
}

// stripe on eight lanes.
inline Lanes8 stripe8(Lanes8 u)
{
	Lanes8 t = u - floorCell8(u) - 0.5f;
	t = 4.0f * (Lanes8)((Ints8)t & 0x7fffffff) - 1.0f;
	return t * (1.5f - 0.5f * t * t);
}

// Each lane of `then` where `keep` is set, else of `otherwise`.
inline Lanes8 select8(Ints8 keep, Lanes8 then, Lanes8 otherwise)
{
	return (Lanes8)(((Ints8)then & keep) | ((Ints8)otherwise & ~keep));
}

// structure for eight points of one surface at once, each lane the scalar one's steps in the same order: a lane adds an
// octave or the rows only where it keeps some of them, as the scalar one skips them, so every lane gives the scalar
// answer bit for bit, signed zeros included; the octaves stop once no lane keeps any of one.
inline Lanes8 structure8(const TinyRenderThermal& thermal, Lanes8 x, Lanes8 y, Lanes8 width)
{
	Lanes8 sum = {0, 0, 0, 0, 0, 0, 0, 0}, px = x, py = y;
	float weight = 1.0f, cell = kCoarsestM;
	for (int k = 0; k < thermal.m_groundOctaves; k++)
	{
		const Lanes8 share = kept8(cell, width);
		const Ints8 any = (Ints8)(share > 0.0f);
		bool none = true;
		for (int l = 0; l < 8; l++)
			none = none && !any[l];
		if (none)
			break;
		sum = select8(any, sum + weight * share * value8(thermal.m_groundSeed + 0x9e3779b9u * (unsigned int)k, px / cell, py / cell), sum);
		const Lanes8 turned = px * kTurnCos - py * kTurnSin;
		py = px * kTurnSin + py * kTurnCos;
		px = turned;
		weight *= thermal.m_groundPersistence;
		cell *= 0.5f;
	}
	Lanes8 out = thermal.m_groundPatchShare * sum * thermal.m_groundNorm;
	const float spacing = thermal.m_groundRowSpacing;
	if (thermal.m_groundRowShare > 0.0f)
	{
		const float reach = spacing * kRowWanderLength;
		const Lanes8 share = kept8(spacing, width);
		const Lanes8 wander = kRowWander * value8(thermal.m_groundSeed ^ 0x5bd1e995u, x / reach, y / reach);
		const Lanes8 u = (x * thermal.m_groundAcross[0] + y * thermal.m_groundAcross[1]) / spacing + wander;
		out = select8((Ints8)(share > 0.0f), out + thermal.m_groundRowShare * share * stripe8(u) * (1.0f / kRowRms), out);
	}
	return out;
}
#endif

// Degrees a structure value `s` adds to a passive surface under a sun of strength `sun` (its luminance times the
// cosine to the surface times the sun's shadow map, 0 with no direct sun).
inline float heat(const TinyRenderThermal& thermal, float s, float sun)
{
	sun = sun < 0.0f ? 0.0f : (sun > 1.0f ? 1.0f : sun);
	const float drive = thermal.m_groundShade + (1.0f - thermal.m_groundShade) * sun;
	return thermal.m_groundAmplitude * drive * s;
}
}  // namespace SwarmGround

#endif  // SWARM_GROUND_H
