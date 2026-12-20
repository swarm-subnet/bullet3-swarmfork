#ifndef TINY_RENDERER_H
#define TINY_RENDERER_H

#include <vector>
#include "geometry.h"
#include "model.h"
#include "Bullet3Common/b3AlignedObjectArray.h"
#include "Bullet3Common/b3Vector3.h"
#include "LinearMath/btAlignedObjectArray.h"
#include "LinearMath/btVector3.h"

#include "tgaimage.h"
#include "SwarmGamma.h"

// ER_SPECULAR_GLINT: a hit blends towards the sky colour of its mirrored view direction, weighted by the
// object's specular colour times a glass Fresnel curve, so a surface seen at a grazing angle reflects
// more sky than one seen straight on. The sky is the horizon-to-zenith gradient of the render, or
// white when the render has none.
struct TinyRenderGlint
{
	bool m_enabled;
	float m_skyHorizon[3];
	float m_skyZenith[3];
	int m_upAxis;

	TinyRenderGlint() : m_enabled(false), m_upAxis(2)
	{
		for (int i = 0; i < 3; i++)
			m_skyHorizon[i] = m_skyZenith[i] = 1.f;
	}

	// Blends lit (0..255 per channel) towards the sky seen along the mirror of toCamera about normal,
	// both unit length, for a surface with the given specular colour. Shared by both colour paths.
	void apply(const float normal[3], const float toCamera[3], const float specular[3], float lit[3]) const
	{
		float nDotV = (normal[0] * toCamera[0] + normal[1] * toCamera[1]) + normal[2] * toCamera[2];
		float side = 1.f;
		if (nDotV < 0.f)
		{
			side = -1.f;
			nDotV = -nDotV;
		}
		const float up = (normal[m_upAxis] * side) * (2.f * nDotV) - toCamera[m_upAxis];
		const float t = up < 0.f ? 0.f : up;
		const float f = 1.f - nDotV;
		const float f2 = f * f;
		const float fresnel = 0.04f + 0.96f * (f2 * f2 * f);
		for (int i = 0; i < 3; i++)
		{
			const float sky = 255.f * (m_skyHorizon[i] + (m_skyZenith[i] - m_skyHorizon[i]) * t);
			const float w = specular[i] * fresnel;
			lit[i] = lit[i] + (sky - lit[i]) * w;
		}
	}

	// The same blend on linear light: lit is 0..1 linear per channel and the sky is decoded to
	// linear from the byte the render paints for it. Ray-cast path with ER_SWARM_LINEAR_LIGHT only.
	void applyLinear(const float normal[3], const float toCamera[3], const float specular[3], float lit[3]) const
	{
		float nDotV = (normal[0] * toCamera[0] + normal[1] * toCamera[1]) + normal[2] * toCamera[2];
		float side = 1.f;
		if (nDotV < 0.f)
		{
			side = -1.f;
			nDotV = -nDotV;
		}
		const float up = (normal[m_upAxis] * side) * (2.f * nDotV) - toCamera[m_upAxis];
		const float t = up < 0.f ? 0.f : up;
		const float f = 1.f - nDotV;
		const float f2 = f * f;
		const float fresnel = 0.04f + 0.96f * (f2 * f2 * f);
		for (int i = 0; i < 3; i++)
		{
			const float sky = swarmUnitToLinear(m_skyHorizon[i] + (m_skyZenith[i] - m_skyHorizon[i]) * t);
			const float w = specular[i] * fresnel;
			lit[i] = lit[i] + (sky - lit[i]) * w;
		}
	}
};

// What ER_SWARM_THERMAL reads from one render object. Without a temperature the surface is passive: it follows the
// air, cooling where it sees the night sky and warming where the sun reaches it.
struct TinyRenderThermal
{
	bool m_hasTemperature;
	float m_temperature;  // degrees Celsius
	float m_emissivity;   // below zero: 0.95, or 0.84 for a VISUAL_SHAPE_GLASS pane
	// A heat map: RGB rows as loaded, owned by the renderer's texture list; the red byte runs m_heatLow to m_heatHigh.
	const unsigned char* m_heatTexels;
	int m_heatWidth;
	int m_heatHeight;
	float m_heatLow;
	float m_heatHigh;
	// How a passive surface reads its own texture: the degrees a texel is warmer per unit of linear luminance over the
	// reference, the reference (below zero: the texture's mean), the least width in texels the texture is read at for
	// its temperature (zero: as the pixel sees it), and the degrees a full sun warms a black surface facing it.
	float m_passiveDetail;
	float m_passiveReference;
	float m_passiveFootprint;
	float m_passiveSun;
	// Ground structure on a passive surface (SwarmGround.h): degrees of its root mean square in a full sun, zero for
	// none; the share left with no direct sun (shade, cloud, night); the amplitude kept from octave to octave; the
	// finest size in metres; the rows' spacing in metres and their across axis; the seed; and what
	// SwarmGround::prepare works out from these.
	float m_groundAmplitude;
	float m_groundShade;
	float m_groundPersistence;
	float m_groundFinest;
	float m_groundRowSpacing;
	float m_groundAcross[2];
	unsigned int m_groundSeed;
	int m_groundOctaves;
	float m_groundNorm;
	float m_groundPatchShare;
	float m_groundRowShare;

	TinyRenderThermal()
		: m_hasTemperature(false), m_temperature(0.f), m_emissivity(-1.f), m_heatTexels(0), m_heatWidth(0), m_heatHeight(0), m_heatLow(0.f), m_heatHigh(0.f), m_passiveDetail(25.f), m_passiveReference(-1.f), m_passiveFootprint(0.f), m_passiveSun(22.f), m_groundAmplitude(0.f), m_groundShade(0.f), m_groundPersistence(0.f), m_groundFinest(1.f), m_groundRowSpacing(1.f), m_groundSeed(0), m_groundOctaves(0), m_groundNorm(0.f), m_groundPatchShare(1.f), m_groundRowShare(0.f)
	{
		m_groundAcross[0] = 0.f;
		m_groundAcross[1] = 1.f;
	}
};

struct TinyRenderObjectData
{
	//Camera
	TinyRender::Matrix m_viewMatrix;
	TinyRender::Matrix m_projectionMatrix;
	TinyRender::Matrix m_viewportMatrix;
	btVector3 m_localScaling;
	btVector3 m_lightDirWorld;
	btVector3 m_lightColor;
	float m_lightDistance;
	float m_lightAmbientCoeff;
	btVector3 m_lightAmbientColor;  // tint on the ambient term, white unless a sky lends its colour
	float m_lightDiffuseCoeff;
	float m_lightSpecularCoeff;

	//Model (vertices, indices, textures, shader)
	TinyRender::Matrix m_modelMatrix;
	TinyRender::Model* m_model;
	//class IShader* m_shader; todo(erwincoumans) expose the shader, for now we use a default shader

	//Output

	TGAImage& m_rgbColorBuffer;
	b3AlignedObjectArray<float>& m_depthBuffer;              //required, hence a reference
	b3AlignedObjectArray<float>* m_shadowBuffer;             //optional, hence a pointer
	b3AlignedObjectArray<int>* m_segmentationMaskBufferPtr;  //optional, hence a pointer

	TinyRenderObjectData(TGAImage& rgbColorBuffer, b3AlignedObjectArray<float>& depthBuffer);
	TinyRenderObjectData(TGAImage& rgbColorBuffer, b3AlignedObjectArray<float>& depthBuffer, b3AlignedObjectArray<int>* segmentationMaskBuffer, int objectIndex);
	TinyRenderObjectData(TGAImage& rgbColorBuffer, b3AlignedObjectArray<float>& depthBuffer, b3AlignedObjectArray<float>* shadowBuffer);
	TinyRenderObjectData(TGAImage& rgbColorBuffer, b3AlignedObjectArray<float>& depthBuffer, b3AlignedObjectArray<float>* shadowBuffer, b3AlignedObjectArray<int>* segmentationMaskBuffer, int objectIndex, int linkIndex);
	virtual ~TinyRenderObjectData();

	void loadModel(const char* fileName, struct CommonFileIOInterface* fileIO);
	void createCube(float HalfExtentsX, float HalfExtentsY, float HalfExtentsZ, struct CommonFileIOInterface* fileIO=0);
	// textureName is the file the texels came from: with one the renderer keeps a single copy per name
	// and the caller may drop its own, and textureImage may be 0 when that copy already exists.
	void registerMeshShape(const float* vertices, int numVertices, const int* indices, int numIndices, const float rgbaColor[4],
						   unsigned char* textureImage = 0, int textureWidth = 0, int textureHeight = 0, const unsigned char* textureAlpha = 0,
						   const char* textureName = 0);

	void registerMesh2(btAlignedObjectArray<btVector3>& vertices, btAlignedObjectArray<btVector3>& normals, btAlignedObjectArray<int>& indices, struct CommonFileIOInterface* fileIO);

	void* m_userData;
	int m_userIndex;
	int m_objectIndex;
	int m_linkIndex;
	bool m_doubleSided;
	bool m_textureFilter;  // ER_TEXTURE_FILTER: bilinear + mipmap sampling instead of nearest texel
	bool m_renderInstanced;  // Keep the mesh unscaled so placements share one ray-cast tree.
	unsigned m_textureRevision;  // Retexturing invalidates a flagged placement's shadow map.
	TinyRender::Matrix m_meshTransform;  // Visual frame and mesh scale deferred until placement.
	void applyMeshTransform();
	// A forest batch: 12 floats per placement of the mesh (3x4 column-major, inside m_meshTransform); empty for one body.
	std::vector<float> m_placements;
	// One placement as a full matrix, for the raster path that draws a batch once per placement.
	TinyRender::Matrix placementMatrix(size_t index) const;
	// The converter's record of how a forest batch's mesh was made, until the model's arrays are released; 0 otherwise.
	void* m_meshSource = 0;
	bool m_renderTreeCache;  // VISUAL_SHAPE_RENDER_TREE_CACHE: the ray-cast tree of this static body is kept on disk
	bool m_glass;  // VISUAL_SHAPE_GLASS: a thin pane on the daylight path, sky by Fresnel plus the tinted view through
	bool m_glassBacked;  // VISUAL_SHAPE_GLASS_BACKED: the pane is a module over a white backsheet, nothing seen through
	TinyRenderThermal m_thermal;
	TinyRenderGlint m_glint;

	btVector3 m_localAABBMin;
	btVector3 m_localAABBMax;
	bool m_hasLocalAABB;

	void computeLocalAABB();
};

class TinyRenderer
{
public:
	static void renderObjectDepth(TinyRenderObjectData& renderData);
	static void renderObject(TinyRenderObjectData& renderData);
	static void renderObjectCameraDepthOnly(TinyRenderObjectData& renderData);
	// Thread-safe depth-only render: explicit matrices and target buffer,
	// no mutation of renderData, so cameras can render concurrently.
	static void renderObjectCameraDepthOnlyInto(const TinyRenderObjectData& renderData,
												const TinyRender::Matrix& viewMatrix,
												const TinyRender::Matrix& projMatrix,
												const TinyRender::Matrix& modelMatrix,
												const TinyRender::Vec3f& localScaling,
												float* zbufferPtr, int width, int height);
};

// Worker thread count for depth-only render/copy loops (SWARM_RENDER_THREADS, default 2).
int b3GetSwarmRenderThreads();

#endif  // TINY_RENDERER_Hbla
