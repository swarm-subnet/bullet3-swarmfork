/* Copyright (C) 2016 Google

This software is provided 'as-is', without any express or implied warranty.
In no event will the authors be held liable for any damages arising from the use of this software.
Permission is granted to anyone to use this software for any purpose,
including commercial applications, and to alter it and redistribute it freely,
subject to the following restrictions:

1. The origin of this software must not be misrepresented; you must not claim that you wrote the original software. If you use this software in a product, an acknowledgment in the product documentation would be appreciated but is not required.
2. Altered source versions must be plainly marked as such, and must not be misrepresented as being the original software.
3. This notice may not be removed or altered from any source distribution.
*/

#include "TinyRendererVisualShapeConverter.h"

#include "../../../../examples/Importers/ImportURDFDemo/URDFImporterInterface.h"
#include "btBulletCollisionCommon.h"
#include "../../../../examples/Importers/ImportObjDemo/LoadMeshFromObj.h"
#include "../../../../examples/Importers/ImportSTLDemo/LoadMeshFromSTL.h"
#include "../../../../examples/Importers/ImportColladaDemo/LoadMeshFromCollada.h"
#include "BulletCollision/CollisionShapes/btShapeHull.h"  //to create a tesselation of a generic btConvexShape
#include "../../../../examples/CommonInterfaces/CommonGUIHelperInterface.h"
#include "Bullet3Common/b3FileUtils.h"
#include <string>
#include <map>
#include <set>
#include <vector>
#include <cstdio>
#include "../../../../examples/Utils/b3ResourcePath.h"
#include "../../../TinyRenderer/TinyRenderer.h"
#include "SwarmDaylight.h"
#include "SwarmGround.h"
#include "SwarmSky.h"
#include "../../../../examples/OpenGLWindow/SimpleCamera.h"
#include "../../../../examples/Importers/ImportMeshUtility/b3ImportMeshUtility.h"
#include <iostream>
#include <fstream>
#include <math.h>
#include "../../../../examples/Importers/ImportURDFDemo/UrdfParser.h"
#include "../../SharedMemoryPublic.h"  //for b3VisualShapeData
#include "../../../TinyRenderer/model.h"
#include "stb_image/stb_image.h"
#include "../../../../examples/OpenGLWindow/ShapeData.h"
#ifdef SWARM_RAYCAST
#include "SwarmRaycast.h"
#endif
struct MyTexture2
{
	unsigned char* textureData1;
	// One byte per texel, 0 for an opaque texture; owned like textureData1.
	unsigned char* m_alpha;
	int m_width;
	int m_height;
	bool m_isCached;
	// The file the texels came from: the renderer then holds the one copy and both pointers above are 0.
	std::string m_name;
};

// File textures kept decoded for the process, so the next world that names one borrows it instead of decoding again.
static std::set<std::string> gPinnedTextures;

// Hands a file-backed texture to the renderer for good: a reference by name replaces the texels, which
// no later reader needs, because the name finds the one copy the renderer keeps from here on.
static void handOverTexture(MyTexture2& texData)
{
	if (texData.m_name.empty())
		return;
	if (!TinyRender::retainSharedTexture(texData.m_name.c_str()))
	{
		// Nothing was registered under the name, so our own texels stay the only copy.
		texData.m_name.clear();
		return;
	}
	if (gPinnedTextures.insert(texData.m_name).second)
		TinyRender::retainSharedTexture(texData.m_name.c_str());
	if (texData.m_isCached)
		b3ImportMeshUtility::releaseCachedTexture(texData.m_name.c_str());
	else
	{
		free(texData.textureData1);
		free(texData.m_alpha);
	}
	texData.textureData1 = 0;
	texData.m_alpha = 0;
	texData.m_isCached = true;
}

struct TinyRendererObjectArray
{
	btAlignedObjectArray<TinyRenderObjectData*> m_renderObjects;
	int m_objectUniqueId;
	int m_linkIndex;
	btTransform m_worldTransform;
	btVector3 m_localScaling;
	// Set while the ray-cast scene has not yet seen this pose, this scaling or a change to one of the render objects.
	bool m_raycastDirty;

	TinyRendererObjectArray()
		: m_raycastDirty(true)
	{
		m_worldTransform.setIdentity();
		m_localScaling.setValue(1, 1, 1);
	}
};

#define START_WIDTH 640
#define START_HEIGHT 480

// The converted render objects of one instanced mesh, kept so the next body that loads the same file and look
// borrows their mesh and texture instead of parsing, building and hashing every triangle again.
struct InstancedPrototype
{
	std::vector<TinyRender::Model*> m_models;
	b3VisualShapeData m_shape;
	// What the models were converted from, so a model whose mesh arrays were released can be converted again.
	UrdfShape m_canonical;
	std::string m_pathPrefix;
	bool m_hasPathPrefix;
	int m_flags;
	bool m_materialsFromMtl;
	// The cached parse of the mesh file, held so a conversion again needs neither the file nor the cache; empty when not cached.
	b3HeldObjParse m_parse;
};

struct TinyRendererVisualShapeConverterInternalData
{
	btHashMap<btHashInt, TinyRendererObjectArray*> m_swRenderInstances;
	std::map<std::string, InstancedPrototype> m_instancedPrototypes;

	// Maps bodyUniqueId to a list of visual shapes belonging to the body.
	btHashMap<btHashInt, btAlignedObjectArray<b3VisualShapeData> > m_visualShapesMap;

	btAlignedObjectArray<unsigned char> m_checkeredTexels;


	int m_upAxis;
	int m_swWidth;
	int m_swHeight;
	TGAImage m_rgbColorBuffer;
	b3AlignedObjectArray<MyTexture2> m_textures;
	b3AlignedObjectArray<float> m_depthBuffer;
	b3AlignedObjectArray<float> m_shadowBuffer;
	b3AlignedObjectArray<int> m_segmentationMaskBuffer;
	btVector3 m_lightDirection;
	bool m_hasLightDirection;
	btVector3 m_lightColor;
	bool m_hasLightColor;
	btVector3 m_skyHorizonColor;
	btVector3 m_skyZenithColor;
	bool m_hasSky;
	b3AlignedObjectArray<float> m_skyInvRayLen;
	int m_skyRayWidth;
	int m_skyRayHeight;
	float m_skyRayInvP00;
	float m_skyRayInvP11;
	bool m_hasSkyClouds;
	int m_skyCloudSeed;
	SwarmSky m_sunSky;  // built on the first ER_SWARM_SKY_SUN render and kept while the sun stays
	float m_lightDistance;
	bool m_hasLightDistance;
	float m_lightAmbientCoeff;
	bool m_hasLightAmbientCoeff;
	float m_lightDiffuseCoeff;
	bool m_hasLightDiffuseCoeff;
	float m_lightSpecularCoeff;
	bool m_hasLightSpecularCoeff;
	float m_shadowLightCoeff;
	// ER_SWARM_DAYLIGHT arguments: the sky photo is per request, the rest keep their last value.
	float m_exposure;
	float m_hazeDistance;
	bool m_hasSkyPhoto;
	int m_skyTextureId;
	float m_skyYaw;
	float m_shadowCoreRadius;
	// ER_SWARM_THERMAL arguments, each kept until the next call sets it.
	float m_airTemperature;
	float m_skyTemperature;
	int m_thermalSeed;
	// ER_SWARM_LOW_LIGHT arguments, each kept until the next call sets it.
	float m_sensorPhotons;
	float m_sensorReadNoise;
	float m_sensorGainCap;
	int m_sensorSeed;
	// The spot light of this request, off unless the request carries one.
	bool m_hasSpotLight;
	float m_spotLight[9];
	bool m_hasShadow;
	int m_flags;
	SimpleCamera m_camera;
	// Counts every change to a shape, a texture or the up axis, for ER_SWARM_FRAME_REUSE; a body's move is not one.
	unsigned long long m_pictureRevision;

	// depth-only camera batch: per-camera buffers rendered in parallel
	btAlignedObjectArray<b3AlignedObjectArray<float> > m_batchDepthBuffers;
	int m_batchCameraCount;
	int m_batchReadCamera;

#ifdef SWARM_RAYCAST
	// Created on the first ER_SWARM_RAYCAST render and kept in step with the render objects from then on.
	SwarmRaycast* m_raycast;
	// Set when a rewritten mesh tree also serves other render objects, so the next sync takes every object.
	bool m_raycastSyncAll;
#endif

	TinyRendererVisualShapeConverterInternalData()
		: m_upAxis(2),
		m_swWidth(START_WIDTH),
		m_swHeight(START_HEIGHT),
		m_rgbColorBuffer(START_WIDTH, START_HEIGHT, TGAImage::RGB),
		m_lightDirection(btVector3(-5, 200, -40)),
		m_hasLightDirection(false),
		m_lightColor(btVector3(1.0, 1.0, 1.0)),
		m_hasLightColor(false),
		m_skyHorizonColor(btVector3(1.0, 1.0, 1.0)),
		m_skyZenithColor(btVector3(1.0, 1.0, 1.0)),
		m_hasSky(false),
		m_skyRayWidth(0),
		m_skyRayHeight(0),
		m_skyRayInvP00(0.f),
		m_skyRayInvP11(0.f),
		m_hasSkyClouds(false),
		m_skyCloudSeed(0),
		m_lightDistance(2.0),
		m_hasLightDistance(false),
		m_lightAmbientCoeff(0.6),
		m_hasLightAmbientCoeff(false),
		m_lightDiffuseCoeff(0.35),
		m_hasLightDiffuseCoeff(false),
		m_lightSpecularCoeff(0.05),
		m_hasLightSpecularCoeff(false),
		m_shadowLightCoeff(0.8f),
		m_exposure(1.0f),
		m_hazeDistance(0.0f),
		m_hasSkyPhoto(false),
		m_skyTextureId(-1),
		m_skyYaw(0.0f),
		m_shadowCoreRadius(0.0f),
		m_airTemperature(20.0f),
		m_skyTemperature(-20.0f),
		m_thermalSeed(0),
		m_sensorPhotons(0.0f),
		m_sensorReadNoise(0.0f),
		m_sensorGainCap(16.0f),
		m_sensorSeed(0),
		m_hasSpotLight(false),
		m_hasShadow(false),
		m_flags(0),
		m_pictureRevision(0),
		m_batchCameraCount(1),
		m_batchReadCamera(0)
#ifdef SWARM_RAYCAST
		, m_raycast(0), m_raycastSyncAll(false)
#endif
	{
		m_depthBuffer.resize(m_swWidth * m_swHeight);
		m_shadowBuffer.resize(m_swWidth * m_swHeight);
		m_segmentationMaskBuffer.resize(m_swWidth * m_swHeight, -1);
	}

	virtual ~TinyRendererVisualShapeConverterInternalData()
	{
#ifdef SWARM_RAYCAST
		delete m_raycast;
#endif
	}

#ifdef SWARM_RAYCAST
	// A forest batch's tree holds its own copy of the mesh, so the render models drop theirs while nothing else holds them.
	static void releaseBatchMesh(TinyRenderObjectData* renderObj);

	// Syncs the render objects changed since the last call, in full-sync order; the mover tree only for mover shadows.
	SwarmRaycast& syncRaycast(bool moverShadows)
	{
		if (!m_raycast)
			m_raycast = new SwarmRaycast();
		for (int n = 0; n < m_swRenderInstances.size(); n++)
		{
			TinyRendererObjectArray** visualArrayPtr = m_swRenderInstances.getAtIndex(n);
			if (0 == visualArrayPtr || !(m_raycastSyncAll || (*visualArrayPtr)->m_raycastDirty))
				continue;
			TinyRendererObjectArray* visualArray = *visualArrayPtr;
			visualArray->m_raycastDirty = false;
			for (int v = 0; v < visualArray->m_renderObjects.size(); v++)
			{
				TinyRenderObjectData* renderObj = visualArray->m_renderObjects[v];
				m_raycast->syncObject(renderObj, visualArray->m_worldTransform, visualArray->m_localScaling);
				if (renderObj->m_meshSource && m_raycast->batchBuilt(renderObj))
					releaseBatchMesh(renderObj);
			}
		}
		m_raycastSyncAll = false;
		m_raycast->commit(moverShadows);
		return *m_raycast;
	}

	// The spot light, the near infrared and the low-light camera of this request onto a colour frame's shading, whose
	// light terms are already filled; `off` is a frame none of them reach, a depth or a thermal one.
	void fillLowLight(SwarmRaycastShading& shading, bool off) const
	{
		shading.m_nearInfrared = !off && (m_flags & ER_SWARM_NEAR_INFRARED) != 0;
		shading.m_lowLight = !off && (m_flags & ER_SWARM_LOW_LIGHT) != 0;
		shading.m_sensorPhotons = m_sensorPhotons;
		shading.m_sensorReadNoise = m_sensorReadNoise;
		shading.m_sensorGainCap = m_sensorGainCap;
		shading.m_sensorSeed = (unsigned int)m_sensorSeed;

		// White balance to the light on level ground: the ambient term plus the direct light by its height.
		const float up = shading.m_lightDir[m_upAxis] > 0.0f ? shading.m_lightDir[m_upAxis] : 0.0f;
		float light[3];
		for (int i = 0; i < 3; i++)
			light[i] = shading.m_ambientCoeff * shading.m_ambientColor[i] + shading.m_diffuseCoeff * up * shading.m_lightColor[i];
		const float white = (0.2126f * light[0] + 0.7152f * light[1]) + 0.0722f * light[2];
		for (int i = 0; i < 3; i++)
			shading.m_whiteBalance[i] = light[i] > 0.0f ? white / light[i] : 1.0f;

		// The near infrared sees the lights by their strength alone.
		if (shading.m_nearInfrared)
		{
			const float sun = (0.2126f * shading.m_lightColor[0] + 0.7152f * shading.m_lightColor[1]) + 0.0722f * shading.m_lightColor[2];
			const float sky = (0.2126f * shading.m_ambientColor[0] + 0.7152f * shading.m_ambientColor[1]) + 0.0722f * shading.m_ambientColor[2];
			for (int i = 0; i < 3; i++)
			{
				shading.m_lightColor[i] = sun;
				shading.m_ambientColor[i] = sky;
			}
		}

		// Half the intensity at the edge of the cone: full inside half its angle, none past 1.32 times it, smooth between.
		const float* spot = m_spotLight;
		float length = 0.0f;
		for (int i = 0; m_hasSpotLight && i < 3; i++)
			length += spot[3 + i] * spot[3 + i];
		length = sqrtf(length);
		shading.m_spot = !off && m_hasSpotLight && length > 0.0f && spot[6] > 0.0f && spot[7] > 0.0f && spot[8] > 0.0f;
		if (!shading.m_spot)
			return;
		const double halfAngle = (double)spot[6] * 0.5 * (3.14159265358979323846 / 180.0);
		for (int i = 0; i < 3; i++)
		{
			shading.m_spotPosition[i] = spot[i];
			shading.m_spotDirection[i] = spot[3 + i] / length;
		}
		shading.m_spotCosInner = (float)swarmCos(0.5 * halfAngle);
		shading.m_spotCosOuter = (float)swarmCos(1.3228756555322954 * halfAngle);
		shading.m_spotRange = spot[7];
		shading.m_spotIntensity = spot[8];
	}
#endif
};

TinyRendererVisualShapeConverter::TinyRendererVisualShapeConverter()
{
	m_data = new TinyRendererVisualShapeConverterInternalData();

	float dist = 1.5;
	float pitch = -10;
	float yaw = -80;
	float targetPos[3] = { 0, 0, 0 };
	m_data->m_camera.setCameraUpAxis(m_data->m_upAxis);
	resetCamera(dist, yaw, pitch, targetPos[0], targetPos[1], targetPos[2]);
}
TinyRendererVisualShapeConverter::~TinyRendererVisualShapeConverter()
{
	resetAll();
	delete m_data;
}

void TinyRendererVisualShapeConverter::setLightDirection(float x, float y, float z)
{
	m_data->m_lightDirection.setValue(x, y, z);
	m_data->m_hasLightDirection = true;
}

void TinyRendererVisualShapeConverter::setLightColor(float x, float y, float z)
{
	m_data->m_lightColor.setValue(x, y, z);
	m_data->m_hasLightColor = true;
}

void TinyRendererVisualShapeConverter::setSkyColor(bool enabled, const float horizonColor[3], const float zenithColor[3])
{
	m_data->m_hasSky = enabled;
	if (enabled)
	{
		m_data->m_skyHorizonColor.setValue(horizonColor[0], horizonColor[1], horizonColor[2]);
		m_data->m_skyZenithColor.setValue(zenithColor[0], zenithColor[1], zenithColor[2]);
	}
}

void TinyRendererVisualShapeConverter::setSkyClouds(bool enabled, int seed)
{
	m_data->m_hasSkyClouds = enabled;
	m_data->m_skyCloudSeed = enabled ? seed : 0;
}

void TinyRendererVisualShapeConverter::setLightDistance(float dist)
{
	m_data->m_lightDistance = dist;
	m_data->m_hasLightDistance = true;
}

void TinyRendererVisualShapeConverter::setShadow(bool hasShadow)
{
	m_data->m_hasShadow = hasShadow;
}
void TinyRendererVisualShapeConverter::setFlags(int flags)
{
	m_data->m_flags = flags;
}

void TinyRendererVisualShapeConverter::setLightAmbientCoeff(float ambientCoeff)
{
	m_data->m_lightAmbientCoeff = ambientCoeff;
	m_data->m_hasLightAmbientCoeff = true;
}

void TinyRendererVisualShapeConverter::setLightDiffuseCoeff(float diffuseCoeff)
{
	m_data->m_lightDiffuseCoeff = diffuseCoeff;
	m_data->m_hasLightDiffuseCoeff = true;
}

void TinyRendererVisualShapeConverter::setLightSpecularCoeff(float specularCoeff)
{
	m_data->m_lightSpecularCoeff = specularCoeff;
	m_data->m_hasLightSpecularCoeff = true;
}

void TinyRendererVisualShapeConverter::setShadowLightCoeff(float shadowLightCoeff)
{
	m_data->m_shadowLightCoeff = shadowLightCoeff;
}

void TinyRendererVisualShapeConverter::setExposure(float exposure)
{
	m_data->m_exposure = exposure > 0.0f ? exposure : 1.0f;
}

void TinyRendererVisualShapeConverter::setHazeDistance(float hazeDistance)
{
	m_data->m_hazeDistance = hazeDistance > 0.0f ? hazeDistance : 0.0f;
}

void TinyRendererVisualShapeConverter::setSkyPhoto(bool enabled, int textureUniqueId, float yawDegrees)
{
	m_data->m_hasSkyPhoto = enabled && textureUniqueId >= 0 && textureUniqueId < m_data->m_textures.size();
	m_data->m_skyTextureId = m_data->m_hasSkyPhoto ? textureUniqueId : -1;
	m_data->m_skyYaw = yawDegrees;
}

void TinyRendererVisualShapeConverter::setShadowCoreRadius(float radius)
{
	m_data->m_shadowCoreRadius = radius > 0.0f ? radius : 0.0f;
}

void TinyRendererVisualShapeConverter::setAirTemperature(float celsius)
{
	m_data->m_airTemperature = celsius;
}

void TinyRendererVisualShapeConverter::setSkyTemperature(float celsius)
{
	m_data->m_skyTemperature = celsius;
}

void TinyRendererVisualShapeConverter::setThermalSeed(int seed)
{
	m_data->m_thermalSeed = seed;
}

void TinyRendererVisualShapeConverter::setSensorPhotons(float photons)
{
	m_data->m_sensorPhotons = photons > 0.0f ? photons : 0.0f;
}

void TinyRendererVisualShapeConverter::setSensorReadNoise(float electrons)
{
	m_data->m_sensorReadNoise = electrons > 0.0f ? electrons : 0.0f;
}

void TinyRendererVisualShapeConverter::setSensorGainCap(float gainCap)
{
	m_data->m_sensorGainCap = gainCap > 0.0f ? gainCap : 16.0f;
}

void TinyRendererVisualShapeConverter::setSensorSeed(int seed)
{
	m_data->m_sensorSeed = seed;
}

void TinyRendererVisualShapeConverter::setSpotLight(bool enabled, const float spot[9])
{
	m_data->m_hasSpotLight = enabled;
	for (int i = 0; enabled && i < 9; i++)
		m_data->m_spotLight[i] = spot[i];
}

// materialGroupsOut, when given, asks for one group per OBJ material instead of one texture and colour per file
static void convertURDFToVisualShape(const UrdfShape* visual, const char* urdfPathPrefix, const btTransform& visualTransform, btAlignedObjectArray<GLInstanceVertex>& verticesOut, btAlignedObjectArray<int>& indicesOut, btAlignedObjectArray<MyTexture2>& texturesOut, b3VisualShapeData& visualShapeOut, struct CommonFileIOInterface* fileIO, int flags, btAlignedObjectArray<b3ImportMeshMaterialGroup>* materialGroupsOut, b3HeldObjParse* parse = 0)
{
	visualShapeOut.m_visualGeometryType = visual->m_geometry.m_type;
	visualShapeOut.m_dimensions[0] = 0;
	visualShapeOut.m_dimensions[1] = 0;
	visualShapeOut.m_dimensions[2] = 0;
	memset(visualShapeOut.m_meshAssetFileName, 0, sizeof(visualShapeOut.m_meshAssetFileName));
#if 0
	if (visual->m_geometry.m_hasLocalMaterial)
	{
		visualShapeOut.m_rgbaColor[0] = visual->m_geometry.m_localMaterial.m_matColor.m_rgbaColor[0];
		visualShapeOut.m_rgbaColor[1] = visual->m_geometry.m_localMaterial.m_matColor.m_rgbaColor[1];
		visualShapeOut.m_rgbaColor[2] = visual->m_geometry.m_localMaterial.m_matColor.m_rgbaColor[2];
		visualShapeOut.m_rgbaColor[3] = visual->m_geometry.m_localMaterial.m_matColor.m_rgbaColor[3];
	}
#endif

	GLInstanceGraphicsShape* glmesh = 0;

	btConvexShape* convexColShape = 0;

	switch (visual->m_geometry.m_type)
	{
	case URDF_GEOM_CYLINDER:
	case URDF_GEOM_CAPSULE:
	{
		btVector3 p1 = visual->m_geometry.m_capsuleFrom;
		btVector3 p2 = visual->m_geometry.m_capsuleTo;
		btTransform tr;
		tr.setIdentity();
		btScalar rad, len;
		btVector3 center(0, 0, 0);
		btVector3 axis(0, 0, 1);
		btAlignedObjectArray<btVector3> vertices;
		int numSteps = 32;

		if (visual->m_geometry.m_hasFromTo)
		{
			btVector3 v = p2 - p1;
			btVector3 dir = v.normalized();
			tr = visual->m_linkLocalFrame;
			len = v.length();
			rad = visual->m_geometry.m_capsuleRadius;
			btVector3 ax1, ax2;
			btPlaneSpace1(dir, ax1, ax2);

			for (int i = 0; i < numSteps; i++)
			{
				{
					btVector3 vert = p1 + ax1 * rad * btSin(SIMD_2_PI * (float(i) / numSteps)) + ax2 * rad * btCos(SIMD_2_PI * (float(i) / numSteps));
					vertices.push_back(vert);
				}
				{
					btVector3 vert = p2 + ax1 * rad * btSin(SIMD_2_PI * (float(i) / numSteps)) + ax2 * rad * btCos(SIMD_2_PI * (float(i) / numSteps));
					vertices.push_back(vert);
				}
			}
			if (visual->m_geometry.m_type == URDF_GEOM_CAPSULE)
			{
				btVector3 pole1 = p1 - dir * rad;
				btVector3 pole2 = p2 + dir * rad;
				vertices.push_back(pole1);
				vertices.push_back(pole2);
			}
		}
		else
		{
			//assume a capsule along the Z-axis, centered at the origin
			tr = visual->m_linkLocalFrame;
			len = visual->m_geometry.m_capsuleHeight;
			rad = visual->m_geometry.m_capsuleRadius;
			for (int i = 0; i < numSteps; i++)
			{
				btVector3 vert(rad * btSin(SIMD_2_PI * (float(i) / numSteps)), rad * btCos(SIMD_2_PI * (float(i) / numSteps)), len / 2.);
				vertices.push_back(vert);
				vert[2] = -len / 2.;
				vertices.push_back(vert);
			}
			if (visual->m_geometry.m_type == URDF_GEOM_CAPSULE)
			{
				btVector3 pole1(0, 0, +len / 2. + rad);
				btVector3 pole2(0, 0, -len / 2. - rad);
				vertices.push_back(pole1);
				vertices.push_back(pole2);
			}
		}
		visualShapeOut.m_localVisualFrame[0] = tr.getOrigin()[0];
		visualShapeOut.m_localVisualFrame[1] = tr.getOrigin()[1];
		visualShapeOut.m_localVisualFrame[2] = tr.getOrigin()[2];
		visualShapeOut.m_localVisualFrame[3] = tr.getRotation()[0];
		visualShapeOut.m_localVisualFrame[4] = tr.getRotation()[1];
		visualShapeOut.m_localVisualFrame[5] = tr.getRotation()[2];
		visualShapeOut.m_localVisualFrame[6] = tr.getRotation()[3];
		visualShapeOut.m_dimensions[0] = len;
		visualShapeOut.m_dimensions[1] = rad;

		btConvexHullShape* cylZShape = new btConvexHullShape(&vertices[0].x(), vertices.size(), sizeof(btVector3));
		//btCapsuleShape* cylZShape = new btCapsuleShape(rad,len);//btConvexHullShape(&vertices[0].x(), vertices.size(), sizeof(btVector3));

		cylZShape->setMargin(0.001);
		convexColShape = cylZShape;
		break;
	}
	case URDF_GEOM_BOX:
	{
		visualShapeOut.m_dimensions[0] = visual->m_geometry.m_boxSize[0];
		visualShapeOut.m_dimensions[1] = visual->m_geometry.m_boxSize[1];
		visualShapeOut.m_dimensions[2] = visual->m_geometry.m_boxSize[2];

		btVector3 extents = visual->m_geometry.m_boxSize;


		int strideInBytes = 9 * sizeof(float);
		int numVertices = sizeof(cube_vertices_textured) / strideInBytes;
		int numIndices = sizeof(cube_indices) / sizeof(int);

		glmesh = new GLInstanceGraphicsShape;
		//		int index = 0;
		glmesh->m_indices = new b3AlignedObjectArray<int>();
		glmesh->m_vertices = new b3AlignedObjectArray<GLInstanceVertex>();

		glmesh->m_indices->resize(numIndices);
		for (int k = 0; k < numIndices; k++)
		{
			glmesh->m_indices->at(k) = cube_indices[k];
		}
		glmesh->m_vertices->resize(numVertices);

		btScalar halfExtentsX = extents[0] * 0.5;
		btScalar halfExtentsY = extents[1] * 0.5;
		btScalar halfExtentsZ = extents[2] * 0.5;
		GLInstanceVertex* verts = &glmesh->m_vertices->at(0);
		btScalar textureScaling = 1;

		for (int i = 0; i < numVertices; i++)
		{

			verts[i].xyzw[0] = halfExtentsX * cube_vertices_textured[i * 9];
			verts[i].xyzw[1] = halfExtentsY * cube_vertices_textured[i * 9 + 1];
			verts[i].xyzw[2] = halfExtentsZ * cube_vertices_textured[i * 9 + 2];
			verts[i].xyzw[3] = cube_vertices_textured[i * 9 + 3];
			verts[i].normal[0] = cube_vertices_textured[i * 9 + 4];
			verts[i].normal[1] = cube_vertices_textured[i * 9 + 5];
			verts[i].normal[2] = cube_vertices_textured[i * 9 + 6];
			verts[i].uv[0] = cube_vertices_textured[i * 9 + 7] * textureScaling;
			verts[i].uv[1] = cube_vertices_textured[i * 9 + 8] * textureScaling;
		}

		glmesh->m_numIndices = numIndices;
		glmesh->m_numvertices = numVertices;


		break;
	}
	case URDF_GEOM_SPHERE:
	{
		visualShapeOut.m_dimensions[0] = visual->m_geometry.m_sphereRadius;

		btScalar radius = visual->m_geometry.m_sphereRadius;
		btSphereShape* sphereShape = new btSphereShape(radius);
		convexColShape = sphereShape;
		convexColShape->setMargin(0.001);
		break;
	}
	case URDF_GEOM_MESH:
	{
		strncpy(visualShapeOut.m_meshAssetFileName, visual->m_geometry.m_meshFileName.c_str(), VISUAL_SHAPE_MAX_PATH_LEN);
		visualShapeOut.m_meshAssetFileName[VISUAL_SHAPE_MAX_PATH_LEN - 1] = 0;

		visualShapeOut.m_dimensions[0] = visual->m_geometry.m_meshScale[0];
		visualShapeOut.m_dimensions[1] = visual->m_geometry.m_meshScale[1];
		visualShapeOut.m_dimensions[2] = visual->m_geometry.m_meshScale[2];

		switch (visual->m_geometry.m_meshFileType)
		{
		case UrdfGeometry::MEMORY_VERTICES:
		{
			glmesh = new GLInstanceGraphicsShape;
			//		int index = 0;
			glmesh->m_indices = new b3AlignedObjectArray<int>();
			glmesh->m_vertices = new b3AlignedObjectArray<GLInstanceVertex>();
			glmesh->m_vertices->resize(visual->m_geometry.m_vertices.size());
			glmesh->m_indices->resize(visual->m_geometry.m_indices.size());

			for (int i = 0; i < visual->m_geometry.m_vertices.size(); i++)
			{
				glmesh->m_vertices->at(i).xyzw[0] = visual->m_geometry.m_vertices[i].x();
				glmesh->m_vertices->at(i).xyzw[1] = visual->m_geometry.m_vertices[i].y();
				glmesh->m_vertices->at(i).xyzw[2] = visual->m_geometry.m_vertices[i].z();
				glmesh->m_vertices->at(i).xyzw[3] = 1;
				btVector3 normal(visual->m_geometry.m_vertices[i]);
				if (visual->m_geometry.m_normals.size() == visual->m_geometry.m_vertices.size())
				{
					normal = visual->m_geometry.m_normals[i];
				}
				else
				{
					normal.safeNormalize();
				}

				btVector3 uv(0.5, 0.5, 0);
				if (visual->m_geometry.m_uvs.size() == visual->m_geometry.m_vertices.size())
				{
					uv = visual->m_geometry.m_uvs[i];
				}
				glmesh->m_vertices->at(i).normal[0] = normal[0];
				glmesh->m_vertices->at(i).normal[1] = normal[1];
				glmesh->m_vertices->at(i).normal[2] = normal[2];
				glmesh->m_vertices->at(i).uv[0] = uv[0];
				glmesh->m_vertices->at(i).uv[1] = uv[1];

			}
			for (int i = 0; i < visual->m_geometry.m_indices.size(); i++)
			{
				glmesh->m_indices->at(i) = visual->m_geometry.m_indices[i];

			}
			glmesh->m_numIndices = visual->m_geometry.m_indices.size();
			glmesh->m_numvertices = visual->m_geometry.m_vertices.size();

			break;
		}
		case UrdfGeometry::FILE_OBJ:
		{
			//glmesh = LoadMeshFromObj(fullPath,visualPathPrefix);
			b3ImportMeshData meshData;

			// A parse given is converted again from memory; otherwise the file is loaded and its parse handed back.
			if (parse && *parse ? b3ImportMeshUtility::meshFromHeldParse(*parse, meshData, materialGroupsOut != 0)
								: b3ImportMeshUtility::loadAndRegisterMeshFromFileInternal(visual->m_geometry.m_meshFileName, meshData, fileIO, materialGroupsOut != 0, true))
			{
				if (parse)
					*parse = meshData.m_parse;
				if (materialGroupsOut)
				{
					for (int i = 0; i < meshData.m_materialGroups.size(); i++)
					{
						b3ImportMeshMaterialGroup group = meshData.m_materialGroups[i];
						group.m_indexStart += indicesOut.size();
						if ((flags & URDF_USE_MATERIAL_TRANSPARANCY_FROM_MTL) == 0)
						{
							group.m_rgbaColor[3] = 1;
						}
						materialGroupsOut->push_back(group);
					}
				}
				if (flags & URDF_USE_MATERIAL_COLORS_FROM_MTL)
				{
					if (meshData.m_flags & B3_IMPORT_MESH_HAS_RGBA_COLOR)
					{
						visualShapeOut.m_rgbaColor[0] = meshData.m_rgbaColor[0];
						visualShapeOut.m_rgbaColor[1] = meshData.m_rgbaColor[1];
						visualShapeOut.m_rgbaColor[2] = meshData.m_rgbaColor[2];

						if (flags & URDF_USE_MATERIAL_TRANSPARANCY_FROM_MTL)
						{
							visualShapeOut.m_rgbaColor[3] = meshData.m_rgbaColor[3];
						}
						else
						{
							visualShapeOut.m_rgbaColor[3] = 1;
						}
					}
				}
				if (meshData.m_textureImage1 || !meshData.m_textureName.empty())
				{
					MyTexture2 texData;
					texData.m_width = meshData.m_textureWidth;
					texData.m_height = meshData.m_textureHeight;
					texData.textureData1 = meshData.m_textureImage1;
					texData.m_alpha = meshData.m_textureAlpha;
					texData.m_isCached = meshData.m_isCached;
					texData.m_name = meshData.m_textureName;
					texturesOut.push_back(texData);
				}
				glmesh = meshData.m_gfxShape;
			}
			break;
		}
		case UrdfGeometry::FILE_STL:

			char relativeFileName[1024];
			if (fileIO->findResourcePath(visual->m_geometry.m_meshFileName.c_str(), relativeFileName, 1024))
			{
				glmesh = LoadMeshFromSTL(relativeFileName, fileIO);
			}
			break;
		case UrdfGeometry::FILE_COLLADA:
		{
			btAlignedObjectArray<GLInstanceGraphicsShape> visualShapes;
			btAlignedObjectArray<ColladaGraphicsInstance> visualShapeInstances;
			btTransform upAxisTrans;
			upAxisTrans.setIdentity();
			float unitMeterScaling = 1;
			int upAxis = 2;

			LoadMeshFromCollada(visual->m_geometry.m_meshFileName.c_str(),
				visualShapes,
				visualShapeInstances,
				upAxisTrans,
				unitMeterScaling,
				upAxis,
				fileIO);

			glmesh = new GLInstanceGraphicsShape;
			//		int index = 0;
			glmesh->m_indices = new b3AlignedObjectArray<int>();
			glmesh->m_vertices = new b3AlignedObjectArray<GLInstanceVertex>();

			for (int i = 0; i < visualShapeInstances.size(); i++)
			{
				ColladaGraphicsInstance* instance = &visualShapeInstances[i];
				GLInstanceGraphicsShape* gfxShape = &visualShapes[instance->m_shapeIndex];

				b3AlignedObjectArray<GLInstanceVertex> verts;
				verts.resize(gfxShape->m_vertices->size());

				int baseIndex = glmesh->m_vertices->size();

				for (int i = 0; i < gfxShape->m_vertices->size(); i++)
				{
					verts[i].normal[0] = gfxShape->m_vertices->at(i).normal[0];
					verts[i].normal[1] = gfxShape->m_vertices->at(i).normal[1];
					verts[i].normal[2] = gfxShape->m_vertices->at(i).normal[2];
					verts[i].uv[0] = gfxShape->m_vertices->at(i).uv[0];
					verts[i].uv[1] = gfxShape->m_vertices->at(i).uv[1];
					verts[i].xyzw[0] = gfxShape->m_vertices->at(i).xyzw[0];
					verts[i].xyzw[1] = gfxShape->m_vertices->at(i).xyzw[1];
					verts[i].xyzw[2] = gfxShape->m_vertices->at(i).xyzw[2];
					verts[i].xyzw[3] = gfxShape->m_vertices->at(i).xyzw[3];
				}

				int curNumIndices = glmesh->m_indices->size();
				int additionalIndices = gfxShape->m_indices->size();
				glmesh->m_indices->resize(curNumIndices + additionalIndices);
				for (int k = 0; k < additionalIndices; k++)
				{
					glmesh->m_indices->at(curNumIndices + k) = gfxShape->m_indices->at(k) + baseIndex;
				}

				//compensate upAxisTrans and unitMeterScaling here
				btMatrix4x4 upAxisMat;
				upAxisMat.setIdentity();
				//								upAxisMat.setPureRotation(upAxisTrans.getRotation());
				btMatrix4x4 unitMeterScalingMat;
				unitMeterScalingMat.setPureScaling(btVector3(unitMeterScaling, unitMeterScaling, unitMeterScaling));
				btMatrix4x4 worldMat = unitMeterScalingMat * upAxisMat * instance->m_worldTransform;
				//btMatrix4x4 worldMat = instance->m_worldTransform;
				int curNumVertices = glmesh->m_vertices->size();
				int additionalVertices = verts.size();
				glmesh->m_vertices->reserve(curNumVertices + additionalVertices);

				for (int v = 0; v < verts.size(); v++)
				{
					btVector3 pos(verts[v].xyzw[0], verts[v].xyzw[1], verts[v].xyzw[2]);
					pos = worldMat * pos;
					verts[v].xyzw[0] = float(pos[0]);
					verts[v].xyzw[1] = float(pos[1]);
					verts[v].xyzw[2] = float(pos[2]);
					glmesh->m_vertices->push_back(verts[v]);
				}
			}
			glmesh->m_numIndices = glmesh->m_indices->size();
			glmesh->m_numvertices = glmesh->m_vertices->size();
			//glmesh = LoadMeshFromCollada(visual->m_geometry.m_meshFileName.c_str());
			break;
		}

		default:
		{
			// should never get here (findExistingMeshFile returns false if it doesn't recognize extension)
			btAssert(0);
		}
		}

		if (glmesh && glmesh->m_vertices && (glmesh->m_numvertices > 0))
		{
			//apply the geometry scaling
			for (int i = 0; i < glmesh->m_vertices->size(); i++)
			{
				glmesh->m_vertices->at(i).xyzw[0] *= visual->m_geometry.m_meshScale[0];
				glmesh->m_vertices->at(i).xyzw[1] *= visual->m_geometry.m_meshScale[1];
				glmesh->m_vertices->at(i).xyzw[2] *= visual->m_geometry.m_meshScale[2];
			}
		}
		else
		{
			if (visual->m_geometry.m_meshFileType != UrdfGeometry::MEMORY_VERTICES)
			{
				b3Warning("issue extracting mesh from COLLADA/STL file %s\n", visual->m_geometry.m_meshFileName.c_str());
			}
		}
		break;
	}  // case mesh
	case URDF_GEOM_HEIGHTFIELD:
	{
		glmesh = new GLInstanceGraphicsShape;
		glmesh->m_scaling[0] = 1;
		glmesh->m_scaling[1] = 1;
		glmesh->m_scaling[2] = 1;
		glmesh->m_scaling[3] = 1;
		//		int index = 0;
		glmesh->m_indices = new b3AlignedObjectArray<int>();
		glmesh->m_vertices = new b3AlignedObjectArray<GLInstanceVertex>();
		glmesh->m_indices->reserve(visual->m_geometry.m_indices.size());
		for (int i = 0; i < visual->m_geometry.m_indices.size(); i++)
		{
			glmesh->m_indices->push_back(visual->m_geometry.m_indices[i]);
		}
		glmesh->m_vertices->reserve(visual->m_geometry.m_vertices.size());
		for (int v = 0; v < visual->m_geometry.m_vertices.size(); v++)
		{
			GLInstanceVertex vtx;
			vtx.xyzw[0] = visual->m_geometry.m_vertices[v].x();
			vtx.xyzw[1] = visual->m_geometry.m_vertices[v].y();
			vtx.xyzw[2] = visual->m_geometry.m_vertices[v].z();
			vtx.xyzw[3] = 1;
			vtx.uv[0] = visual->m_geometry.m_uvs[v].x();
			vtx.uv[1] = visual->m_geometry.m_uvs[v].y();
			vtx.normal[0] = visual->m_geometry.m_normals[v].x();
			vtx.normal[1] = visual->m_geometry.m_normals[v].y();
			vtx.normal[2] = visual->m_geometry.m_normals[v].z();
			glmesh->m_vertices->push_back(vtx);
		}

		glmesh->m_numIndices = glmesh->m_indices->size();
		glmesh->m_numvertices = glmesh->m_vertices->size();
		break;
	}
	case URDF_GEOM_PLANE:
	{
		glmesh = new GLInstanceGraphicsShape;
		//		int index = 0;
		glmesh->m_indices = new b3AlignedObjectArray<int>();
		glmesh->m_vertices = new b3AlignedObjectArray<GLInstanceVertex>();
		glmesh->m_indices->push_back(0);
		glmesh->m_indices->push_back(1);
		glmesh->m_indices->push_back(2);
		glmesh->m_indices->push_back(0);
		glmesh->m_indices->push_back(2);
		glmesh->m_indices->push_back(3);
		glmesh->m_scaling[0] = 1;
		glmesh->m_scaling[1] = 1;
		glmesh->m_scaling[2] = 1;
		glmesh->m_scaling[3] = 1;

		btScalar planeConst = 0;
		btVector3 planeNormal = visual->m_geometry.m_planeNormal;
		btVector3 planeOrigin = planeNormal * planeConst;
		btVector3 vec0, vec1;
		btPlaneSpace1(planeNormal, vec0, vec1);

		btScalar vecLen = 128;
		btVector3 verts[4];

		verts[0] = planeOrigin + vec0 * vecLen + vec1 * vecLen;
		verts[1] = planeOrigin - vec0 * vecLen + vec1 * vecLen;
		verts[2] = planeOrigin - vec0 * vecLen - vec1 * vecLen;
		verts[3] = planeOrigin + vec0 * vecLen - vec1 * vecLen;

		GLInstanceVertex vtx;
		vtx.xyzw[0] = verts[0][0]; vtx.xyzw[1] = verts[0][1]; vtx.xyzw[2] = 0; vtx.xyzw[3] = 0;
		vtx.normal[0] = 0; vtx.normal[1] = 0; vtx.normal[2] = 1;
		vtx.uv[0] = vecLen; vtx.uv[1] = vecLen;
		glmesh->m_vertices->push_back(vtx);

		vtx.xyzw[0] = verts[1][0]; vtx.xyzw[1] = verts[1][1]; vtx.xyzw[2] = 0; vtx.xyzw[3] = 0;
		vtx.normal[0] = 0; vtx.normal[1] = 0; vtx.normal[2] = 1;
		vtx.uv[0] = 0; vtx.uv[1] = vecLen;
		glmesh->m_vertices->push_back(vtx);

		vtx.xyzw[0] = verts[2][0]; vtx.xyzw[1] = verts[2][1]; vtx.xyzw[2] = 0; vtx.xyzw[3] = 0;
		vtx.normal[0] = 0; vtx.normal[1] = 0; vtx.normal[2] = 1;
		vtx.uv[0] = 0; vtx.uv[1] = 0;
		glmesh->m_vertices->push_back(vtx);

		vtx.xyzw[0] = verts[3][0]; vtx.xyzw[1] = verts[3][1]; vtx.xyzw[2] = 0; vtx.xyzw[3] = 0;
		vtx.normal[0] = 0; vtx.normal[1] = 0; vtx.normal[2] = 1;
		vtx.uv[0] = vecLen; vtx.uv[1] = 0;
		glmesh->m_vertices->push_back(vtx);

		glmesh->m_numIndices = glmesh->m_indices->size();
		glmesh->m_numvertices = glmesh->m_vertices->size();
		break;
	}
	default:
	{
		b3Warning("TinyRenderer: unknown visual geometry type %i\n", visual->m_geometry.m_type);
	}
	}

	//if we have a convex, tesselate into localVertices/localIndices
	if ((glmesh == 0) && convexColShape)
	{
		btShapeHull* hull = new btShapeHull(convexColShape);
		hull->buildHull(0.0);
		{
			//	int strideInBytes = 9*sizeof(float);
			int numVertices = hull->numVertices();
			int numIndices = hull->numIndices();

			glmesh = new GLInstanceGraphicsShape;
			//	int index = 0;
			glmesh->m_indices = new b3AlignedObjectArray<int>();
			glmesh->m_vertices = new b3AlignedObjectArray<GLInstanceVertex>();

			for (int i = 0; i < numVertices; i++)
			{
				GLInstanceVertex vtx;
				btVector3 pos = hull->getVertexPointer()[i];
				vtx.xyzw[0] = pos.x();
				vtx.xyzw[1] = pos.y();
				vtx.xyzw[2] = pos.z();
				vtx.xyzw[3] = 1.f;
				btVector3 normal = pos.safeNormalize();
				vtx.normal[0] = normal.x();
				vtx.normal[1] = normal.y();
				vtx.normal[2] = normal.z();
				btScalar u = btAtan2(normal[0], normal[2]) / (2 * SIMD_PI) + 0.5;
				btScalar v = normal[1] * 0.5 + 0.5;
				vtx.uv[0] = u;
				vtx.uv[1] = v;
				glmesh->m_vertices->push_back(vtx);
			}

			btAlignedObjectArray<int> indices;
			for (int i = 0; i < numIndices; i++)
			{
				glmesh->m_indices->push_back(hull->getIndexPointer()[i]);
			}

			glmesh->m_numvertices = glmesh->m_vertices->size();
			glmesh->m_numIndices = glmesh->m_indices->size();
		}
		delete hull;
		delete convexColShape;
		convexColShape = 0;
	}

	if (glmesh && glmesh->m_numIndices > 0 && glmesh->m_numvertices > 0)
	{
		int baseIndex = verticesOut.size();

		for (int i = 0; i < glmesh->m_indices->size(); i++)
		{
			indicesOut.push_back(glmesh->m_indices->at(i) + baseIndex);
		}

		for (int i = 0; i < glmesh->m_vertices->size(); i++)
		{
			GLInstanceVertex& v = glmesh->m_vertices->at(i);
			btVector3 vert(v.xyzw[0], v.xyzw[1], v.xyzw[2]);
			btVector3 vt = visualTransform * vert;
			v.xyzw[0] = vt[0];
			v.xyzw[1] = vt[1];
			v.xyzw[2] = vt[2];
			btVector3 triNormal(v.normal[0], v.normal[1], v.normal[2]);
			triNormal = visualTransform.getBasis() * triNormal;
			v.normal[0] = triNormal[0];
			v.normal[1] = triNormal[1];
			v.normal[2] = triNormal[2];
			verticesOut.push_back(v);
		}
	}
	delete glmesh;
}

static btVector4 sGoogleyColors[4] =
{
	btVector4(60. / 256., 186. / 256., 84. / 256., 1),
	btVector4(244. / 256., 194. / 256., 13. / 256., 1),
	btVector4(219. / 256., 50. / 256., 54. / 256., 1),
	btVector4(72. / 256., 133. / 256., 237. / 256., 1),

	//btVector4(1,1,0,1),
};

// Draws a render object on the raster path: a forest batch once per placement, anything else once.
static void drawPlacements(TinyRenderObjectData& obj, void (*draw)(TinyRenderObjectData&))
{
	if (obj.m_placements.empty())
	{
		draw(obj);
		return;
	}
	const TinyRender::Matrix base = obj.m_modelMatrix;
	for (size_t p = 0; p * 12 < obj.m_placements.size(); p++)
	{
		obj.m_modelMatrix = base * obj.placementMatrix(p);
		draw(obj);
	}
	obj.m_modelMatrix = base;
}

// One material group's vertex range and its indices rebased to the range's first vertex, as the group's render model takes them.
static int groupSlice(const btAlignedObjectArray<int>& indices, const b3ImportMeshMaterialGroup& group, btAlignedObjectArray<int>& groupIndices, int& firstVertex)
{
	firstVertex = indices[group.m_indexStart];
	int lastVertex = firstVertex;
	for (int i = 1; i < group.m_indexCount; i++)
	{
		firstVertex = btMin(firstVertex, indices[group.m_indexStart + i]);
		lastVertex = btMax(lastVertex, indices[group.m_indexStart + i]);
	}
	groupIndices.resize(group.m_indexCount);
	for (int i = 0; i < group.m_indexCount; i++)
		groupIndices[i] = indices[group.m_indexStart + i] - firstVertex;
	return lastVertex - firstVertex + 1;
}

// Converts a prototype again from its held parse and refills every model of it whose mesh arrays were released.
static void restorePrototypeMeshes(void* context)
{
	InstancedPrototype& prototype = *(InstancedPrototype*)context;
	b3HeldObjParse parse = prototype.m_parse;
	b3VisualShapeData shape;
	memset(&shape, 0, sizeof(shape));
	btAlignedObjectArray<MyTexture2> textures;
	btAlignedObjectArray<GLInstanceVertex> vertices;
	btAlignedObjectArray<int> indices;
	btAlignedObjectArray<b3ImportMeshMaterialGroup> materialGroups;
	btTransform identity;
	identity.setIdentity();
	convertURDFToVisualShape(&prototype.m_canonical, prototype.m_hasPathPrefix ? prototype.m_pathPrefix.c_str() : 0, identity, vertices, indices,
							 textures, shape, 0, prototype.m_flags, prototype.m_materialsFromMtl ? &materialGroups : 0, &parse);
	if (vertices.size() && indices.size() && materialGroups.size())
	{
		for (int g = 0; g < materialGroups.size() && g < (int)prototype.m_models.size(); g++)
		{
			btAlignedObjectArray<int> groupIndices;
			int firstVertex = 0;
			const int numVertices = groupSlice(indices, materialGroups[g], groupIndices, firstVertex);
			prototype.m_models[g]->restoreMeshArrays(&vertices[firstVertex].xyzw[0], numVertices, &groupIndices[0], groupIndices.size());
		}
	}
	else if (vertices.size() && indices.size() && prototype.m_models.size())
		prototype.m_models[0]->restoreMeshArrays(&vertices[0].xyzw[0], vertices.size(), &indices[0], indices.size());
}

#ifdef SWARM_RAYCAST
void TinyRendererVisualShapeConverterInternalData::releaseBatchMesh(TinyRenderObjectData* renderObj)
{
	InstancedPrototype* prototype = (InstancedPrototype*)renderObj->m_meshSource;
	renderObj->m_meshSource = 0;
	// Held by the prototype and this batch alone, so any later reader of the arrays is one the prototype outlives;
	// without a parse held in memory nothing could refill them, so they stay.
	if (prototype->m_parse && renderObj->m_model->meshOwners() == 2)
		renderObj->m_model->releaseMeshArrays(restorePrototypeMeshes, prototype);
}
#endif

// The render models of one instanced mesh, converted once: every body and forest placement that draws it
// borrows them. The models are built exactly as a plain body's would be, so a borrowed copy draws the same.
static const InstancedPrototype& instancedPrototype(TinyRendererVisualShapeConverterInternalData* data, const std::string& key,
												   const UrdfShape& canonical, const char* pathPrefix, const float rgbaColor[4],
												   const btVector3& specularColor, bool materialsFromMtl, CommonFileIOInterface* fileIO)
{
	std::map<std::string, InstancedPrototype>::iterator found = data->m_instancedPrototypes.find(key);
	if (found != data->m_instancedPrototypes.end())
		return found->second;
	InstancedPrototype& prototype = data->m_instancedPrototypes[key];
	prototype.m_canonical = canonical;
	prototype.m_hasPathPrefix = pathPrefix != 0;
	prototype.m_pathPrefix = pathPrefix ? pathPrefix : "";
	prototype.m_flags = data->m_flags;
	prototype.m_materialsFromMtl = materialsFromMtl;
	b3VisualShapeData& shape = prototype.m_shape;
	memset(&shape, 0, sizeof(shape));
	for (int i = 0; i < 4; i++)
		shape.m_rgbaColor[i] = rgbaColor[i];
	shape.m_localVisualFrame[6] = 1;
	shape.m_openglTextureId = -1;
	shape.m_tinyRendererTextureId = -1;
	shape.m_textureUniqueId = -1;
	btAlignedObjectArray<MyTexture2> textures;
	btAlignedObjectArray<GLInstanceVertex> vertices;
	btAlignedObjectArray<int> indices;
	btAlignedObjectArray<b3ImportMeshMaterialGroup> materialGroups;
	btTransform identity;
	identity.setIdentity();
	convertURDFToVisualShape(&canonical, pathPrefix, identity, vertices, indices, textures, shape, fileIO, data->m_flags, materialsFromMtl ? &materialGroups : 0,
							 &prototype.m_parse);
	const float color[4] = {(float)shape.m_rgbaColor[0], (float)shape.m_rgbaColor[1], (float)shape.m_rgbaColor[2], (float)shape.m_rgbaColor[3]};
	if (vertices.size() && indices.size() && materialGroups.size())
	{
		for (int g = 0; g < materialGroups.size(); g++)
		{
			const b3ImportMeshMaterialGroup& group = materialGroups[g];
			btAlignedObjectArray<int> groupIndices;
			int firstVertex = 0;
			const int numVertices = groupSlice(indices, group, groupIndices, firstVertex);
			const float groupColor[4] = {(float)group.m_rgbaColor[0], (float)group.m_rgbaColor[1], (float)group.m_rgbaColor[2], (float)group.m_rgbaColor[3]};
			TinyRender::Model* model = new TinyRender::Model();
			model->setColorRGBA(groupColor);
			if (group.m_textureImage || !group.m_textureName.empty())
				model->setDiffuseTextureFromData(group.m_textureImage, group.m_textureWidth, group.m_textureHeight, group.m_textureAlpha, group.m_textureName.c_str());
			model->setMeshFromArrays(&vertices[firstVertex].xyzw[0], numVertices, &groupIndices[0], groupIndices.size());
			const float groupSpecular[3] = {(float)group.m_specularColor[0], (float)group.m_specularColor[1], (float)group.m_specularColor[2]};
			model->setSpecularColor(groupSpecular);
			prototype.m_models.push_back(model);
			if (group.m_textureImage || !group.m_textureName.empty())
			{
				MyTexture2 texData;
				texData.m_width = group.m_textureWidth;
				texData.m_height = group.m_textureHeight;
				texData.textureData1 = group.m_textureImage;
				texData.m_alpha = group.m_textureAlpha;
				texData.m_isCached = group.m_isCached;
				texData.m_name = group.m_textureName;
				handOverTexture(texData);
				if (shape.m_tinyRendererTextureId < 0)
					shape.m_tinyRendererTextureId = data->m_textures.size();
				data->m_textures.push_back(texData);
			}
		}
	}
	else if (vertices.size() && indices.size())
	{
		TinyRender::Model* model = new TinyRender::Model();
		model->setColorRGBA(color);
		if (textures.size() && (textures[0].textureData1 || !textures[0].m_name.empty()))
			model->setDiffuseTextureFromData(textures[0].textureData1, textures[0].m_width, textures[0].m_height, textures[0].m_alpha, textures[0].m_name.c_str());
		model->setMeshFromArrays(&vertices[0].xyzw[0], vertices.size(), &indices[0], indices.size());
		if (textures.size())
			handOverTexture(textures[0]);
		const float specular[3] = {(float)specularColor[0], (float)specularColor[1], (float)specularColor[2]};
		model->setSpecularColor(specular);
		prototype.m_models.push_back(model);
	}
	for (int i = 0; i < textures.size(); i++)
	{
		shape.m_tinyRendererTextureId = data->m_textures.size();
		data->m_textures.push_back(textures[i]);
	}
	return prototype;
}

// A .fst forest file: the OBJ meshes it names, and for each mesh 12 floats per placement (3x4 column-major).
struct ForestFile
{
	std::vector<std::string> m_meshes;
	std::vector<std::vector<float> > m_placements;
};

// Adds one placement "x y z qx qy qz qw sx sy sz" to its mesh: the scaled rotation, then the origin, as a column-major 3x4.
static void addForestPlacement(ForestFile& out, int index, const double v[10])
{
	const double x = v[0], y = v[1], z = v[2], qx = v[3], qy = v[4], qz = v[5], qw = v[6], sx = v[7], sy = v[8], sz = v[9];
	const double r[3][3] = {{1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)},
							{2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)},
							{2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)}};
	const double scale[3] = {sx, sy, sz};
	const double origin[3] = {x, y, z};
	std::vector<float>& placements = out.m_placements[index];
	for (int c = 0; c < 3; c++)
		for (int row = 0; row < 3; row++)
			placements.push_back((float)(r[row][c] * scale[c]));
	for (int row = 0; row < 3; row++)
		placements.push_back((float)origin[row]);
}

// Reads "mesh <obj path relative to the file>" lines, then "<mesh index> x y z qx qy qz qw sx sy sz" lines;
// '#' starts a comment. False when the file cannot be read or names no mesh.
static bool readForestFile(const std::string& fileName, CommonFileIOInterface* fileIO, ForestFile& out)
{
	char found[1024];
	std::string path = fileName;
	if (fileIO && fileIO->findResourcePath(fileName.c_str(), found, sizeof(found)))
		path = found;
	std::ifstream in(path.c_str(), std::ios::in | std::ios::binary);
	if (!in)
		return false;
	const size_t slash = path.find_last_of("/\\");
	const std::string folder = slash == std::string::npos ? std::string() : path.substr(0, slash + 1);
	std::string line;
	while (std::getline(in, line))
	{
		if (line.empty() || line[0] == '#')
			continue;
		if (line.compare(0, 5, "mesh ") == 0)
		{
			std::string mesh = line.substr(5);
			while (!mesh.empty() && (mesh[mesh.size() - 1] == '\r' || mesh[mesh.size() - 1] == ' '))
				mesh.erase(mesh.size() - 1);
			out.m_meshes.push_back(mesh.size() && mesh[0] == '/' ? mesh : folder + mesh);
			out.m_placements.push_back(std::vector<float>());
			continue;
		}
		// Or one "binary <rows>" line, then those eleven numbers per row as little-endian doubles, with no text to parse.
		if (line.compare(0, 7, "binary ") == 0)
		{
			// The rows the line names must all be in the file, so a damaged count cannot ask for more memory than that.
			const std::streampos start = in.tellg();
			in.seekg(0, std::ios::end);
			const unsigned long long left = (unsigned long long)(in.tellg() - start);
			in.seekg(start);
			const unsigned long long rows = strtoull(line.c_str() + 7, 0, 10);
			if (rows > left / (11 * sizeof(double)))
				return false;
			std::vector<double> values((size_t)rows * 11);
			if (rows && !in.read((char*)&values[0], (std::streamsize)(values.size() * sizeof(double))))
				return false;
			for (size_t i = 0; i < (size_t)rows; i++)
			{
				const double* row = &values[i * 11];
				// Range first, so a NaN or a huge value is never cast to int.
				if (row[0] >= 0.0 && row[0] < (double)out.m_meshes.size() && row[0] == (double)(int)row[0])
					addForestPlacement(out, (int)row[0], row + 1);
			}
			break;
		}
		int index = -1;
		double v[10];
		if (sscanf(line.c_str(), "%d %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf", &index, &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6], &v[7], &v[8], &v[9]) != 11 ||
			index < 0 || index >= (int)out.m_meshes.size())
			continue;
		addForestPlacement(out, index, v);
	}
	return !out.m_meshes.empty();
}

int  TinyRendererVisualShapeConverter::convertVisualShapes(
	int linkIndex, const char* pathPrefix, const btTransform& localInertiaFrame,
	const UrdfLink* linkPtr, const UrdfModel* model, int orgGraphicsUniqueId,
	int bodyUniqueId, struct CommonFileIOInterface* fileIO)

{
	m_data->m_pictureRevision++;
	int uniqueId = orgGraphicsUniqueId;
	btAssert(orgGraphicsUniqueId >= 0);
	btAssert(linkPtr);  // TODO: remove if (not doing it now, because diff will be 50+ lines)
	if (linkPtr)
	{
		bool useVisual;
		int cnt = 0;
		if (linkPtr->m_visualArray.size() > 0)
		{
			useVisual = true;
			cnt = linkPtr->m_visualArray.size();
		}
		else
		{
			// We have to see something, take collision shape. Useful for MuJoCo xml, where there are no explicit visual shapes.
			useVisual = false;
			cnt = linkPtr->m_collisionArray.size();
		}

		for (int v1 = 0; v1 < cnt; v1++)
		{
			btAlignedObjectArray<MyTexture2> textures;
			btAlignedObjectArray<GLInstanceVertex> vertices;
			btAlignedObjectArray<int> indices;
			btTransform startTrans;
			startTrans.setIdentity();
			//int graphicsIndex = -1;

			const UrdfShape* vis;
			if (useVisual)
			{
				vis = &linkPtr->m_visualArray[v1];
			}
			else
			{
				vis = &linkPtr->m_collisionArray[v1];
			}
			btTransform childTrans = vis->m_linkLocalFrame;

			int colorIndex = linkIndex;  //colObj? colObj->getBroadphaseHandle()->getUid() & 3 : 0;
			if (colorIndex < 0)
				colorIndex = 0;
			colorIndex &= 3;
			btVector4 color;
			color = (m_data->m_flags & URDF_GOOGLEY_UNDEFINED_COLORS) ? sGoogleyColors[colorIndex] : btVector4(1, 1, 1, 1);
			float rgbaColor[4] = { (float)color[0], (float)color[1], (float)color[2], (float)color[3] };
			btVector3 specularColor = UrdfMaterialColor().m_specularColor;
			//if (colObj->getCollisionShape()->getShapeType()==STATIC_PLANE_PROXYTYPE)
			//{
			//	color.setValue(1,1,1,1);
			//}
			if (model)
			{
				if (useVisual)
				{
					btHashString matName(linkPtr->m_visualArray[v1].m_materialName.c_str());
					UrdfMaterial* const* matPtr = model->m_materials[matName];
					if (matPtr)
					{
						for (int i = 0; i < 4; i++)
						{
							rgbaColor[i] = (*matPtr)->m_matColor.m_rgbaColor[i];
						}
						specularColor = (*matPtr)->m_matColor.m_specularColor;
						//printf("UrdfMaterial %s, rgba = %f,%f,%f,%f\n",mat->m_name.c_str(),mat->m_rgbaColor[0],mat->m_rgbaColor[1],mat->m_rgbaColor[2],mat->m_rgbaColor[3]);
						//m_data->m_linkColors.insert(linkIndex,mat->m_rgbaColor);
					}
					else
					{
						///programmatic created models may have the color in the visual
						if (vis && vis->m_geometry.m_hasLocalMaterial)
						{
							for (int i = 0; i < 4; i++)
							{
								rgbaColor[i] = vis->m_geometry.m_localMaterial.m_matColor.m_rgbaColor[i];
							}
							specularColor = vis->m_geometry.m_localMaterial.m_matColor.m_specularColor;
						}
					}
				}
			}
			else
			{
				if (vis && vis->m_geometry.m_hasLocalMaterial)
				{
					for (int i = 0; i < 4; i++)
					{
						rgbaColor[i] = vis->m_geometry.m_localMaterial.m_matColor.m_rgbaColor[i];
					}
					specularColor = vis->m_geometry.m_localMaterial.m_matColor.m_specularColor;
				}
			}

			TinyRendererObjectArray** visualsPtr = m_data->m_swRenderInstances[uniqueId];
			if (visualsPtr == 0)
			{
				m_data->m_swRenderInstances.insert(uniqueId, new TinyRendererObjectArray);
			}
			visualsPtr = m_data->m_swRenderInstances[uniqueId];

			btAssert(visualsPtr);
			TinyRendererObjectArray* visuals = *visualsPtr;
			visuals->m_objectUniqueId = bodyUniqueId;
			visuals->m_linkIndex = linkIndex;
			visuals->m_raycastDirty = true;

			b3VisualShapeData visualShape;
			visualShape.m_objectUniqueId = bodyUniqueId;
			visualShape.m_linkIndex = linkIndex;
			visualShape.m_localVisualFrame[0] = vis->m_linkLocalFrame.getOrigin()[0];
			visualShape.m_localVisualFrame[1] = vis->m_linkLocalFrame.getOrigin()[1];
			visualShape.m_localVisualFrame[2] = vis->m_linkLocalFrame.getOrigin()[2];
			visualShape.m_localVisualFrame[3] = vis->m_linkLocalFrame.getRotation()[0];
			visualShape.m_localVisualFrame[4] = vis->m_linkLocalFrame.getRotation()[1];
			visualShape.m_localVisualFrame[5] = vis->m_linkLocalFrame.getRotation()[2];
			visualShape.m_localVisualFrame[6] = vis->m_linkLocalFrame.getRotation()[3];
			visualShape.m_rgbaColor[0] = rgbaColor[0];
			visualShape.m_rgbaColor[1] = rgbaColor[1];
			visualShape.m_rgbaColor[2] = rgbaColor[2];
			visualShape.m_rgbaColor[3] = rgbaColor[3];
			visualShape.m_openglTextureId = -1;
			visualShape.m_tinyRendererTextureId = -1;
			visualShape.m_textureUniqueId = -1;

			bool doubleSided = useVisual && (linkPtr->m_visualArray[v1].m_flags & eVISUAL_SHAPE_DOUBLE_SIDED_MULTIBODY) != 0;
			bool materialsFromMtl = useVisual && (linkPtr->m_visualArray[v1].m_flags & eVISUAL_SHAPE_MATERIALS_FROM_MTL) != 0;
			bool renderInstanced = useVisual && (linkPtr->m_visualArray[v1].m_flags & eVISUAL_SHAPE_RENDER_INSTANCED) != 0;
			bool renderTreeCache = useVisual && (linkPtr->m_visualArray[v1].m_flags & eVISUAL_SHAPE_RENDER_TREE_CACHE) != 0;
			bool glass = useVisual && (linkPtr->m_visualArray[v1].m_flags & eVISUAL_SHAPE_GLASS) != 0;
			bool glassBacked = useVisual && (linkPtr->m_visualArray[v1].m_flags & eVISUAL_SHAPE_GLASS_BACKED) != 0;

			TinyRender::Matrix meshTransform = TinyRender::Matrix::identity();
			if (renderInstanced)
			{
				btScalar frame[16];
				(localInertiaFrame.inverse() * childTrans).getOpenGLMatrix(frame);
				for (int r = 0; r < 4; r++)
					for (int c = 0; c < 4; c++)
						meshTransform[r][c] = (float)frame[c * 4 + r] *
							((c < 3 && vis->m_geometry.m_type == URDF_GEOM_MESH) ? (float)vis->m_geometry.m_meshScale[c] : 1.0f);
			}

			// An instanced mesh converts to the same canonical render models whatever its pose and scale, so the file,
			// the flags and the look are the whole key; a forest file draws each of its meshes as one batch.
			if (renderInstanced && vis->m_geometry.m_type == URDF_GEOM_MESH)
			{
				char look[320];
				snprintf(look, sizeof(look), "|%d|%d|%a|%a|%a|%a|%a|%a|%a", linkPtr->m_visualArray[v1].m_flags, m_data->m_flags,
						 rgbaColor[0], rgbaColor[1], rgbaColor[2], rgbaColor[3],
						 (double)specularColor[0], (double)specularColor[1], (double)specularColor[2]);
				const std::string prefix(pathPrefix ? pathPrefix : "");
				ForestFile forest;
				const bool isForest = vis->m_geometry.m_meshFileType == UrdfGeometry::FILE_FOREST;
				if (isForest && !readForestFile(vis->m_geometry.m_meshFileName, fileIO, forest))
					b3Warning("cannot read forest file %s\n", vis->m_geometry.m_meshFileName.c_str());
				if (!isForest)
				{
					forest.m_meshes.push_back(vis->m_geometry.m_meshFileName);
					forest.m_placements.push_back(std::vector<float>());
				}
				const InstancedPrototype* first = 0;
				for (size_t mesh = 0; mesh < forest.m_meshes.size(); mesh++)
				{
					if (isForest && forest.m_placements[mesh].empty())
						continue;
					UrdfShape canonical = *vis;
					canonical.m_geometry.m_meshScale.setValue(1, 1, 1);
					if (isForest)
					{
						canonical.m_geometry.m_meshFileName = forest.m_meshes[mesh];
						canonical.m_geometry.m_meshFileType = UrdfGeometry::FILE_OBJ;
					}
					const InstancedPrototype& prototype = instancedPrototype(m_data, prefix + "|" + canonical.m_geometry.m_meshFileName + look, canonical,
																			  pathPrefix, rgbaColor, specularColor, materialsFromMtl, fileIO);
					if (!first)
						first = &prototype;
					for (size_t m = 0; m < prototype.m_models.size(); m++)
					{
						TinyRenderObjectData* tinyObj = new TinyRenderObjectData(m_data->m_rgbColorBuffer, m_data->m_depthBuffer, &m_data->m_shadowBuffer, &m_data->m_segmentationMaskBuffer, bodyUniqueId, linkIndex);
						tinyObj->m_doubleSided = doubleSided;
						tinyObj->m_renderTreeCache = renderTreeCache;
						tinyObj->m_renderInstanced = renderInstanced;
						tinyObj->m_meshTransform = meshTransform;
						tinyObj->m_glass = glass;
						tinyObj->m_glassBacked = glassBacked;
						tinyObj->m_placements = forest.m_placements[mesh];
						tinyObj->m_model = new TinyRender::Model();
						tinyObj->m_model->shareFrom(*prototype.m_models[m]);
						if (isForest)
							tinyObj->m_meshSource = (void*)&prototype;
						tinyObj->computeLocalAABB();
						visuals->m_renderObjects.push_back(tinyObj);
					}
				}
				b3VisualShapeData shape = visualShape;
				if (first)
				{
					shape = first->m_shape;
					shape.m_objectUniqueId = bodyUniqueId;
					shape.m_linkIndex = linkIndex;
					for (int i = 0; i < 7; i++)
						shape.m_localVisualFrame[i] = visualShape.m_localVisualFrame[i];
				}
				strncpy(shape.m_meshAssetFileName, vis->m_geometry.m_meshFileName.c_str(), VISUAL_SHAPE_MAX_PATH_LEN);
				shape.m_meshAssetFileName[VISUAL_SHAPE_MAX_PATH_LEN - 1] = 0;
				for (int axis = 0; axis < 3; axis++)
					shape.m_dimensions[axis] = vis->m_geometry.m_meshScale[axis];
				btAlignedObjectArray<b3VisualShapeData>* shapes = m_data->m_visualShapesMap[shape.m_objectUniqueId];
				if (!shapes)
				{
					m_data->m_visualShapesMap.insert(shape.m_objectUniqueId, btAlignedObjectArray<b3VisualShapeData>());
					shapes = m_data->m_visualShapesMap[shape.m_objectUniqueId];
				}
				shapes->push_back(shape);
				continue;
			}
			btAlignedObjectArray<b3ImportMeshMaterialGroup> materialGroups;
			{
				B3_PROFILE("convertURDFToVisualShape");
				// Keep scale and visual pose out of the mesh hash for shared local trees.
				UrdfShape canonical;
				const UrdfShape* source = vis;
				btTransform visualTransform = localInertiaFrame.inverse() * childTrans;
				if (renderInstanced)
				{
					canonical = *vis;
					canonical.m_geometry.m_meshScale.setValue(1, 1, 1);
					source = &canonical;
					visualTransform.setIdentity();
				}
				convertURDFToVisualShape(source, pathPrefix, visualTransform, vertices, indices, textures, visualShape, fileIO, m_data->m_flags, materialsFromMtl ? &materialGroups : 0);
				if (renderInstanced && vis->m_geometry.m_type == URDF_GEOM_MESH)
					for (int axis = 0; axis < 3; axis++)
						visualShape.m_dimensions[axis] = vis->m_geometry.m_meshScale[axis];
				if ((vis->m_geometry.m_type == URDF_GEOM_PLANE) || (vis->m_geometry.m_type == URDF_GEOM_HEIGHTFIELD))
				{
					int texWidth = 1024;
					int texHeight = 1024;
					if (m_data->m_checkeredTexels.size() == 0)
					{

						int red = 173;
						int green = 199;
						int blue = 255;
						//create a textured surface

						m_data->m_checkeredTexels.resize(texWidth * texHeight * 3);
						for (int i = 0; i < texWidth * texHeight * 3; i++)
							m_data->m_checkeredTexels[i] = 255;

						for (int i = 0; i < texWidth; i++)
						{
							for (int j = 0; j < texHeight; j++)
							{
								int a = i < texWidth / 2 ? 1 : 0;
								int b = j < texWidth / 2 ? 1 : 0;

								if (a == b)
								{
									m_data->m_checkeredTexels[(i + j * texWidth) * 3 + 0] = red;
									m_data->m_checkeredTexels[(i + j * texWidth) * 3 + 1] = green;
									m_data->m_checkeredTexels[(i + j * texWidth) * 3 + 2] = blue;
								}
							}
						}
					}
					MyTexture2 texData;
					texData.m_width = texWidth;
					texData.m_height = texHeight;
					texData.textureData1 = &m_data->m_checkeredTexels[0];
					texData.m_alpha = 0;
					texData.m_isCached = true;
					textures.push_back(texData);
				}
			}

			rgbaColor[0] = visualShape.m_rgbaColor[0];
			rgbaColor[1] = visualShape.m_rgbaColor[1];
			rgbaColor[2] = visualShape.m_rgbaColor[2];
			rgbaColor[3] = visualShape.m_rgbaColor[3];

			if (vertices.size() && indices.size() && materialGroups.size())
			{
				// one render object per material, all under the same body and link
				for (int g = 0; g < materialGroups.size(); g++)
				{
					const b3ImportMeshMaterialGroup& group = materialGroups[g];
					int firstVertex = indices[group.m_indexStart];
					int lastVertex = firstVertex;
					for (int i = 1; i < group.m_indexCount; i++)
					{
						int vertexIndex = indices[group.m_indexStart + i];
						firstVertex = btMin(firstVertex, vertexIndex);
						lastVertex = btMax(lastVertex, vertexIndex);
					}
					btAlignedObjectArray<int> groupIndices;
					groupIndices.resize(group.m_indexCount);
					for (int i = 0; i < group.m_indexCount; i++)
					{
						groupIndices[i] = indices[group.m_indexStart + i] - firstVertex;
					}
					float groupColor[4] = { (float)group.m_rgbaColor[0], (float)group.m_rgbaColor[1], (float)group.m_rgbaColor[2], (float)group.m_rgbaColor[3] };

					TinyRenderObjectData* tinyObj = new TinyRenderObjectData(m_data->m_rgbColorBuffer, m_data->m_depthBuffer, &m_data->m_shadowBuffer, &m_data->m_segmentationMaskBuffer, bodyUniqueId, linkIndex);
					tinyObj->m_doubleSided = doubleSided;
					tinyObj->m_renderTreeCache = renderTreeCache;
					tinyObj->m_renderInstanced = renderInstanced;
					tinyObj->m_meshTransform = meshTransform;
					tinyObj->m_glass = glass;
					tinyObj->m_glassBacked = glassBacked;
					tinyObj->registerMeshShape(&vertices[firstVertex].xyzw[0], lastVertex - firstVertex + 1, &groupIndices[0], groupIndices.size(), groupColor,
						group.m_textureImage, group.m_textureWidth, group.m_textureHeight, group.m_textureAlpha, group.m_textureName.c_str());
					float groupSpecular[3] = { (float)group.m_specularColor[0], (float)group.m_specularColor[1], (float)group.m_specularColor[2] };
					tinyObj->m_model->setSpecularColor(groupSpecular);
					visuals->m_renderObjects.push_back(tinyObj);

					if (group.m_textureImage || !group.m_textureName.empty())
					{
						MyTexture2 texData;
						texData.m_width = group.m_textureWidth;
						texData.m_height = group.m_textureHeight;
						texData.textureData1 = group.m_textureImage;
						texData.m_alpha = group.m_textureAlpha;
						texData.m_isCached = group.m_isCached;
						texData.m_name = group.m_textureName;
						handOverTexture(texData);
						if (visualShape.m_tinyRendererTextureId < 0)
						{
							visualShape.m_tinyRendererTextureId = m_data->m_textures.size();
						}
						m_data->m_textures.push_back(texData);
					}
				}
			}
			else if (vertices.size() && indices.size())
			{
				TinyRenderObjectData* tinyObj = new TinyRenderObjectData(m_data->m_rgbColorBuffer, m_data->m_depthBuffer, &m_data->m_shadowBuffer, &m_data->m_segmentationMaskBuffer, bodyUniqueId, linkIndex);
				tinyObj->m_doubleSided = doubleSided;
				tinyObj->m_renderTreeCache = renderTreeCache;
				tinyObj->m_renderInstanced = renderInstanced;
				tinyObj->m_meshTransform = meshTransform;
				tinyObj->m_glass = glass;
				tinyObj->m_glassBacked = glassBacked;
				unsigned char* textureImage1 = 0;
				const unsigned char* textureAlpha = 0;
				int textureWidth = 0;
				int textureHeight = 0;
				bool isCached = false;
				std::string textureName;
				if (textures.size())
				{
					textureImage1 = textures[0].textureData1;
					textureAlpha = textures[0].m_alpha;
					textureWidth = textures[0].m_width;
					textureHeight = textures[0].m_height;
					isCached = textures[0].m_isCached;
					textureName = textures[0].m_name;
				}

				{
					B3_PROFILE("registerMeshShape");

					tinyObj->registerMeshShape(&vertices[0].xyzw[0], vertices.size(), &indices[0], indices.size(), rgbaColor,
						textureImage1, textureWidth, textureHeight, textureAlpha, textureName.c_str());
				}
				if (textures.size())
				{
					handOverTexture(textures[0]);
				}
				float specular[3] = { (float)specularColor[0], (float)specularColor[1], (float)specularColor[2] };
				tinyObj->m_model->setSpecularColor(specular);
				visuals->m_renderObjects.push_back(tinyObj);
			}

			btAssert(textures.size() <= 1);
			for (int i = 0; i < textures.size(); i++)
			{
				visualShape.m_tinyRendererTextureId = m_data->m_textures.size();
				m_data->m_textures.push_back(textures[i]);
			}
			btAlignedObjectArray<b3VisualShapeData>* shapes = m_data->m_visualShapesMap[visualShape.m_objectUniqueId];
			if (!shapes)
			{
				m_data->m_visualShapesMap.insert(visualShape.m_objectUniqueId, btAlignedObjectArray<b3VisualShapeData>());
				shapes = m_data->m_visualShapesMap[visualShape.m_objectUniqueId];
			}
			shapes->push_back(visualShape);
		}
	}

	return uniqueId;
}

int TinyRendererVisualShapeConverter::registerShapeAndInstance( const b3VisualShapeData& visualShape, const float* vertices, int numvertices, const int* indices, int numIndices, int primitiveType, int textureId, int orgGraphicsUniqueId, int bodyUniqueId, int linkIndex)
{
	m_data->m_pictureRevision++;
	btAlignedObjectArray<b3VisualShapeData>* shapes1 =
		m_data->m_visualShapesMap[bodyUniqueId];
	if (!shapes1)
	{
		m_data->m_visualShapesMap.insert(bodyUniqueId,
			btAlignedObjectArray<b3VisualShapeData>());
		shapes1 = m_data->m_visualShapesMap[bodyUniqueId];
	}
	if (numvertices && numIndices)
	{
		TinyRenderObjectData* tinyObj = new TinyRenderObjectData(m_data->m_rgbColorBuffer, m_data->m_depthBuffer, &m_data->m_shadowBuffer, &m_data->m_segmentationMaskBuffer, bodyUniqueId, linkIndex);
		//those are primary soft bodies, possibly cloth, make them double-sided by default
		tinyObj->m_doubleSided = true;

		float rgbaColor[4] = { (float)visualShape.m_rgbaColor[0],(float)visualShape.m_rgbaColor[1],(float)visualShape.m_rgbaColor[2],(float)visualShape.m_rgbaColor[3] };
		{
			B3_PROFILE("registerMeshShape");


			tinyObj->registerMeshShape(vertices,
				numvertices,
				indices,
				numIndices,
				rgbaColor,
				m_data->m_textures[textureId].textureData1, m_data->m_textures[textureId].m_width, m_data->m_textures[textureId].m_height,
				m_data->m_textures[textureId].m_alpha, m_data->m_textures[textureId].m_name.c_str());
		}

		TinyRendererObjectArray** visualsPtr = m_data->m_swRenderInstances[orgGraphicsUniqueId];
		if (visualsPtr == 0)
		{
			m_data->m_swRenderInstances.insert(orgGraphicsUniqueId, new TinyRendererObjectArray);
		}
		visualsPtr = m_data->m_swRenderInstances[orgGraphicsUniqueId];

		if (visualsPtr && *visualsPtr)
		{
			TinyRendererObjectArray* visuals = *visualsPtr;
			if (visuals)
			{
				visuals->m_linkIndex = linkIndex;
				visuals->m_objectUniqueId = bodyUniqueId;
				visuals->m_renderObjects.push_back(tinyObj);
				visuals->m_raycastDirty = true;
			}
			
			shapes1->push_back(visualShape);
		}
	}

	return orgGraphicsUniqueId;
}

void TinyRendererVisualShapeConverter::updateShape(int shapeUniqueId, const btVector3* vertices, int numVertices, const btVector3* normals, int numNormals)
{
	m_data->m_pictureRevision++;
	TinyRendererObjectArray** visualsPtr = m_data->m_swRenderInstances[shapeUniqueId];
	if (visualsPtr != 0)
	{

		TinyRendererObjectArray* visuals = *visualsPtr;
		if (visuals->m_renderObjects.size() == 1)
		{
			TinyRenderObjectData* renderObj = visuals->m_renderObjects[0];

			if (renderObj->m_model->nverts() == numVertices)
			{
				visuals->m_raycastDirty = true;
#ifdef SWARM_RAYCAST
				if (m_data->m_raycast && m_data->m_raycast->meshChanged(renderObj))
					m_data->m_raycastSyncAll = true;
#endif
				TinyRender::Vec3f* verts = renderObj->m_model->readWriteVertices();
				//just do a sync
				for (int i = 0; i < numVertices; i++)
				{
					const btVector3& vtx = vertices[i];
					verts[i].x = vtx.x();
					verts[i].y = vtx.y();
					verts[i].z = vtx.z();
				}
				if (renderObj->m_model->nnormals() == numNormals)
				{
					TinyRender::Vec3f* norms = renderObj->m_model->readWriteNormals();
					for (int i = 0; i < numNormals; i++)
					{
						const btVector3& normal = normals[i];
						norms[i].x = normal.x();
						norms[i].y = normal.y();
						norms[i].z = normal.z();
					}
				}
			}
		}
	}
}

int TinyRendererVisualShapeConverter::getNumVisualShapes(int bodyUniqueId)
{
	btAlignedObjectArray<b3VisualShapeData>* shapes = m_data->m_visualShapesMap[bodyUniqueId];
	if (shapes)
	{
		return shapes->size();
	}
	return 0;
}

int TinyRendererVisualShapeConverter::getVisualShapesData(int bodyUniqueId, int shapeIndex, struct b3VisualShapeData* shapeData)
{
	btAlignedObjectArray<b3VisualShapeData>* shapes = m_data->m_visualShapesMap[bodyUniqueId];
	if (!shapes)
	{
		return 0;
	}
	if (shapes->size() <= shapeIndex)
	{
		return 0;
	}
	*shapeData = shapes->at(shapeIndex);
	return 1;
}

void TinyRendererVisualShapeConverter::changeInstanceFlags(int bodyUniqueId, int linkIndex, int shapeIndex, int flags)
{
	m_data->m_pictureRevision++;
	bool doubleSided = (flags & (eVISUAL_SHAPE_DOUBLE_SIDED | eVISUAL_SHAPE_DOUBLE_SIDED_MULTIBODY)) != 0;
	bool glass = (flags & eVISUAL_SHAPE_GLASS) != 0;
	bool glassBacked = (flags & eVISUAL_SHAPE_GLASS_BACKED) != 0;
	btAlignedObjectArray<b3VisualShapeData>* shapes = m_data->m_visualShapesMap[bodyUniqueId];
	if (!shapes)
	{
		return;
	}
	int start = -1;

	for (int i = 0; i < m_data->m_swRenderInstances.size(); i++)
	{
		TinyRendererObjectArray** ptrptr = m_data->m_swRenderInstances.getAtIndex(i);
		if (ptrptr && *ptrptr)
		{
			TinyRendererObjectArray* visuals = *ptrptr;
			if ((bodyUniqueId == visuals->m_objectUniqueId) && (linkIndex == visuals->m_linkIndex))
			{
				visuals->m_raycastDirty = true;
				for (int q = 0; q < visuals->m_renderObjects.size(); q++)
				{
					if (shapeIndex < 0 || q == shapeIndex)
					{
						visuals->m_renderObjects[q]->m_doubleSided = doubleSided;
						visuals->m_renderObjects[q]->m_glass = glass;
						visuals->m_renderObjects[q]->m_glassBacked = glassBacked;
					}
				}
			}
		}
	}

}

void TinyRendererVisualShapeConverter::changeRGBAColor(int bodyUniqueId, int linkIndex, int shapeIndex, const double rgbaColor[4])
{
	m_data->m_pictureRevision++;
	btAlignedObjectArray<b3VisualShapeData>* shapes = m_data->m_visualShapesMap[bodyUniqueId];
	if (!shapes)
	{
		return;
	}
	int start = -1;
	for (int i = 0; i < shapes->size(); i++)
	{
		if (shapes->at(i).m_linkIndex == linkIndex)
		{
			shapes->at(i).m_rgbaColor[0] = rgbaColor[0];
			shapes->at(i).m_rgbaColor[1] = rgbaColor[1];
			shapes->at(i).m_rgbaColor[2] = rgbaColor[2];
			shapes->at(i).m_rgbaColor[3] = rgbaColor[3];
		}
	}

	for (int i = 0; i < m_data->m_swRenderInstances.size(); i++)
	{
		TinyRendererObjectArray** ptrptr = m_data->m_swRenderInstances.getAtIndex(i);
		if (ptrptr && *ptrptr)
		{
			float rgba[4] = { (float)rgbaColor[0], (float)rgbaColor[1], (float)rgbaColor[2], (float)rgbaColor[3] };
			TinyRendererObjectArray* visuals = *ptrptr;
			if ((bodyUniqueId == visuals->m_objectUniqueId) && (linkIndex == visuals->m_linkIndex))
			{
				visuals->m_raycastDirty = true;
				for (int q = 0; q < visuals->m_renderObjects.size(); q++)
				{
					if (shapeIndex < 0 || q == shapeIndex)
					{
						visuals->m_renderObjects[q]->m_model->setColorRGBA(rgba);
					}
				}
			}
		}
	}
}

void TinyRendererVisualShapeConverter::changeSpecularColor(int bodyUniqueId, int linkIndex, int shapeIndex, const double specularColor[3])
{
	m_data->m_pictureRevision++;
	float rgb[3] = { (float)specularColor[0], (float)specularColor[1], (float)specularColor[2] };
	for (int i = 0; i < m_data->m_swRenderInstances.size(); i++)
	{
		TinyRendererObjectArray** ptrptr = m_data->m_swRenderInstances.getAtIndex(i);
		if (!ptrptr || !*ptrptr)
			continue;
		TinyRendererObjectArray* visuals = *ptrptr;
		if ((bodyUniqueId != visuals->m_objectUniqueId) || (linkIndex != visuals->m_linkIndex))
			continue;
		for (int q = 0; q < visuals->m_renderObjects.size(); q++)
		{
			if (shapeIndex < 0 || q == shapeIndex)
			{
				visuals->m_renderObjects[q]->m_model->setSpecularColor(rgb);
			}
		}
	}
}

void TinyRendererVisualShapeConverter::setUpAxis(int axis)
{
	m_data->m_pictureRevision++;
	m_data->m_upAxis = axis;
	m_data->m_camera.setCameraUpAxis(axis);
	m_data->m_camera.update();
}
void TinyRendererVisualShapeConverter::resetCamera(float camDist, float yaw, float pitch, float camPosX, float camPosY, float camPosZ)
{
	m_data->m_camera.setCameraDistance(camDist);
	m_data->m_camera.setCameraPitch(pitch);
	m_data->m_camera.setCameraYaw(yaw);
	m_data->m_camera.setCameraTargetPosition(camPosX, camPosY, camPosZ);
	m_data->m_camera.setAspectRatio((float)m_data->m_swWidth / (float)m_data->m_swHeight);
	m_data->m_camera.update();
}

void TinyRendererVisualShapeConverter::clearBuffers(TGAColor& clearColor)
{
	const float farPlane = m_data->m_camera.getCameraFrustumFar();
	const bool depthOnly = (m_data->m_flags & ER_DEPTH_ONLY) != 0;
	const bool noSeg = (m_data->m_flags & ER_NO_SEGMENTATION_MASK) != 0;
	const int numPixels = m_data->m_swWidth * m_data->m_swHeight;

	float* depth = numPixels ? &m_data->m_depthBuffer[0] : 0;
	for (int i = 0; i < numPixels; ++i)
		depth[i] = -farPlane;

	if (!depthOnly && numPixels)
	{
		// The first row is set pixel by pixel, then copied into every other row.
		for (int x = 0; x < m_data->m_swWidth; ++x)
			m_data->m_rgbColorBuffer.set(x, 0, clearColor);
		unsigned char* rgb = m_data->m_rgbColorBuffer.buffer();
		const size_t rowBytes = (size_t)m_data->m_swWidth * m_data->m_rgbColorBuffer.get_bytespp();
		for (int y = 1; y < m_data->m_swHeight; ++y)
			memcpy(rgb + y * rowBytes, rgb, rowBytes);

		// Only the rasterised path draws into the shadow buffer.
		float* shadow = (m_data->m_flags & ER_SWARM_RAYCAST) == 0 ? &m_data->m_shadowBuffer[0] : 0;
		for (int i = 0; shadow && i < numPixels; ++i)
			shadow[i] = -1e30f;
	}

	if (!noSeg)
	{
		int* seg = numPixels ? &m_data->m_segmentationMaskBuffer[0] : 0;
		for (int i = 0; i < numPixels; ++i)
			seg[i] = -1;
	}
}

static unsigned char skyByte(float v)
{
	v = v < 0.f ? 0.f : (v > 1.f ? 1.f : v);
	return (unsigned char)(v * 255.f + 0.5f);
}

// The sky behind one frame: each pixel's view ray is lifted to world space and either read from the
// sun sky map, or its component along the up axis blends horizon (level or below) into zenith
// (straight up).
struct SkyView
{
	int m_width;
	int m_height;
	float m_invP00;
	float m_invP11;
	const float* m_view;
	const SwarmSky* m_sunSky;
	bool m_daylight;
	float m_horizon[3];
	float m_rise[3];
	float m_up[3];
	const float* m_invRayLen;

	// The colour of column x of buffer row y, in the row order of the rasterised path, before its flip.
	void paint(int x, int y, unsigned char out[3]) const
	{
		// Camera-space ray for the pixel is (ndcX / P00, ndcY / P11, -1); rotating it into
		// world space takes the rows of the inverse view rotation, the sun sky all three.
		const float dy = (2.f * (y + 0.5f) / m_height - 1.f) * m_invP11;
		const float dx = (2.f * (x + 0.5f) / m_width - 1.f) * m_invP00;
		if (m_sunSky)
		{
			const float wx = m_view[0] * dx + m_view[1] * dy - m_view[2];
			const float wy = m_view[4] * dx + m_view[5] * dy - m_view[6];
			const float wz = m_view[8] * dx + m_view[9] * dy - m_view[10];
			if (m_daylight)
				m_sunSky->lookupDisplay(wx, wy, wz, out);
			else
				m_sunSky->lookup(wx, wy, wz, out);
			return;
		}
		// The shader stores channels as R, G, B at bytes 0, 1, 2 of each pixel.
		float t = (m_up[0] * dx + m_up[1] * dy - m_up[2]) * m_invRayLen[y * m_width + x];
		t = t < 0.f ? 0.f : t;
		out[0] = skyByte(m_horizon[0] + m_rise[0] * t);
		out[1] = skyByte(m_horizon[1] + m_rise[1] * t);
		out[2] = skyByte(m_horizon[2] + m_rise[2] * t);
	}
};

#ifdef SWARM_RAYCAST
// The sky of the pixels the ray caster finds empty; its rows run in output order, so its row r is buffer row height - 1 - r.
struct RaycastSky : public SwarmRaycast::Background
{
	const SkyView* m_sky;

	void pixel(int row, int col, unsigned char out[3]) const
	{
		m_sky->paint(col, m_sky->m_height - 1 - row, out);
	}
};
#endif

// Fills `sky` for this camera, and the per-pixel ray lengths a flat sky reads when the frame size or projection changed.
static void prepareSky(TinyRendererVisualShapeConverterInternalData* data, const float viewMat[16], const float projMat[16], const SwarmSky* sunSky,
					   bool daylight, SkyView& sky)
{
	const int width = data->m_swWidth;
	const int height = data->m_swHeight;
	const int up = data->m_upAxis;
	sky.m_width = width;
	sky.m_height = height;
	sky.m_invP00 = 1.f / projMat[0];
	sky.m_invP11 = 1.f / projMat[5];
	sky.m_view = viewMat;
	sky.m_sunSky = sunSky;
	sky.m_daylight = daylight;
	sky.m_invRayLen = 0;
	if (sunSky)
		return;
	for (int i = 0; i < 3; i++)
	{
		sky.m_horizon[i] = (float)data->m_skyHorizonColor[i];
		sky.m_rise[i] = (float)data->m_skyZenithColor[i] - sky.m_horizon[i];
		sky.m_up[i] = viewMat[up * 4 + i];
	}

	// The ray lengths depend only on the resolution and projection, so they are kept between frames.
	const float invP00 = sky.m_invP00;
	const float invP11 = sky.m_invP11;
	if (data->m_skyRayWidth != width || data->m_skyRayHeight != height || data->m_skyRayInvP00 != invP00 || data->m_skyRayInvP11 != invP11)
	{
		data->m_skyInvRayLen.resize(width * height);
		for (int y = 0; y < height; ++y)
		{
			const float dy = (2.f * (y + 0.5f) / height - 1.f) * invP11;
			for (int x = 0; x < width; ++x)
			{
				const float dx = (2.f * (x + 0.5f) / width - 1.f) * invP00;
				data->m_skyInvRayLen[y * width + x] = 1.f / sqrtf(dx * dx + dy * dy + 1.f);
			}
		}
		data->m_skyRayWidth = width;
		data->m_skyRayHeight = height;
		data->m_skyRayInvP00 = invP00;
		data->m_skyRayInvP11 = invP11;
	}
	sky.m_invRayLen = &data->m_skyInvRayLen[0];
}

// Colour buffer only: every pixel takes its sky, for the rasterised path to draw over.
void TinyRendererVisualShapeConverter::paintSky(const float viewMat[16], const float projMat[16], const SwarmSky* sunSky, bool daylight)
{
	SkyView sky;
	prepareSky(m_data, viewMat, projMat, sunSky, daylight, sky);
	const int bytespp = m_data->m_rgbColorBuffer.get_bytespp();
	unsigned char* pixel = m_data->m_rgbColorBuffer.buffer();
	for (int y = 0; y < sky.m_height; ++y)
		for (int x = 0; x < sky.m_width; ++x, pixel += bytespp)
			sky.paint(x, y, pixel);
}

void TinyRendererVisualShapeConverter::setBatchReadCamera(int camIndex)
{
	m_data->m_batchReadCamera = camIndex;
}

bool TinyRendererVisualShapeConverter::renderDepthBatch(const float* viewMatrices, int numCameras, const float projMat[16], bool forceRender)
{
	if (numCameras < 1 || numCameras > 16)
		return false;
	if ((m_data->m_flags & ER_DEPTH_ONLY) == 0)
		return false;
	if (!forceRender && m_data->m_batchCameraCount == numCameras)
		return true;

	const int width = m_data->m_swWidth;
	const int height = m_data->m_swHeight;
	const int numPixels = width * height;
	if (numPixels <= 0)
		return false;

	float nearVal = projMat[14] / (projMat[10] - 1);
	float farVal = projMat[14] / (projMat[10] + 1);
	m_data->m_camera.setCameraFrustumNear(nearVal);
	m_data->m_camera.setCameraFrustumFar(farVal);

	m_data->m_batchDepthBuffers.resize(numCameras);
	for (int c = 0; c < numCameras; c++)
	{
		m_data->m_batchDepthBuffers[c].resize(numPixels);
	}

	// Gather the scene once; transforms were synced by the caller.
	struct BatchDrawObj
	{
		TinyRenderObjectData* m_obj;
		float m_modelMat[16];
		btVector3 m_scaling;
		btVector3 m_wMin;
		btVector3 m_wMax;
		bool m_hasAABB;
	};
	btAlignedObjectArray<BatchDrawObj> drawObjs;
	drawObjs.reserve(m_data->m_swRenderInstances.size());
	for (int n = 0; n < m_data->m_swRenderInstances.size(); n++)
	{
		TinyRendererObjectArray** visualArrayPtr = m_data->m_swRenderInstances.getAtIndex(n);
		if (0 == visualArrayPtr)
			continue;
		TinyRendererObjectArray* visualArray = *visualArrayPtr;
		for (int v = 0; v < visualArray->m_renderObjects.size(); v++)
		{
			BatchDrawObj& rec = drawObjs.expand();
			rec.m_obj = visualArray->m_renderObjects[v];
			ATTRIBUTE_ALIGNED16(btScalar glMat[16]);
			visualArray->m_worldTransform.getOpenGLMatrix(glMat);
			for (int m = 0; m < 16; m++)
			{
				rec.m_modelMat[m] = (float)glMat[m];
			}
			rec.m_scaling = visualArray->m_localScaling;
			if (rec.m_obj->m_renderInstanced)
			{
				for (int r = 0; r < 4; r++)
					for (int c = 0; c < 4; c++)
						rec.m_obj->m_modelMatrix[r][c] = rec.m_modelMat[c * 4 + r];
				rec.m_obj->m_localScaling = rec.m_scaling;
				rec.m_obj->applyMeshTransform();
				for (int r = 0; r < 4; r++)
					for (int c = 0; c < 4; c++)
						rec.m_modelMat[c * 4 + r] = rec.m_obj->m_modelMatrix[r][c];
				rec.m_scaling.setValue(1, 1, 1);
			}
			rec.m_hasAABB = rec.m_obj->m_hasLocalAABB;
			if (rec.m_hasAABB)
			{
				btVector3 sMin, sMax;
				for (int ax = 0; ax < 3; ax++)
				{
					float lo = rec.m_obj->m_localAABBMin[ax] * rec.m_scaling[ax];
					float hi = rec.m_obj->m_localAABBMax[ax] * rec.m_scaling[ax];
					sMin[ax] = btMin(lo, hi);
					sMax[ax] = btMax(lo, hi);
				}
				for (int i = 0; i < 3; i++)
				{
					rec.m_wMin[i] = rec.m_modelMat[12 + i];
					rec.m_wMax[i] = rec.m_modelMat[12 + i];
					for (int j = 0; j < 3; j++)
					{
						float a = rec.m_modelMat[j * 4 + i] * sMin[j];
						float b = rec.m_modelMat[j * 4 + i] * sMax[j];
						rec.m_wMin[i] += btMin(a, b);
						rec.m_wMax[i] += btMax(a, b);
					}
				}
			}
		}
	}

	const int renderThreads = b3GetSwarmRenderThreads();

	if ((m_data->m_flags & ER_SWARM_RAYCAST) != 0)
	{
#ifdef SWARM_RAYCAST
		const SwarmRaycast& raycast = m_data->syncRaycast(false);
		// All cameras go into one tile schedule, so the threads share the whole batch, not one camera each.
		btAlignedObjectArray<SwarmRaycast::Target> targets;
		targets.resize(numCameras);
		for (int cam = 0; cam < numCameras; cam++)
		{
			float* zbuf = &m_data->m_batchDepthBuffers[cam][0];
			for (int i = 0; i < numPixels; i++)
				zbuf[i] = -farVal;
			targets[cam].m_view = &viewMatrices[cam * 16];
			targets[cam].m_depth = zbuf;
			targets[cam].m_seg = 0;
			targets[cam].m_rgb = 0;
			targets[cam].m_background = 0;
		}
		raycast.render(&targets[0], numCameras, projMat, width, height, 0, renderThreads, (m_data->m_flags & ER_ALPHA_CUTOUT) != 0);
#else
		b3Warning("ER_SWARM_RAYCAST requested but this build has no ray-cast backend");
#endif
		m_data->m_batchCameraCount = numCameras;
		m_data->m_batchReadCamera = 0;
		return true;
	}

#pragma omp parallel for num_threads(renderThreads) schedule(dynamic, 1) if(renderThreads > 1 && numCameras > 1)
	for (int cam = 0; cam < numCameras; cam++)
	{
		float* zbuf = &m_data->m_batchDepthBuffers[cam][0];
		for (int i = 0; i < numPixels; i++)
		{
			zbuf[i] = -farVal;
		}

		const float* viewMat = &viewMatrices[cam * 16];

		float pvMat[16];
		for (int r = 0; r < 4; r++)
			for (int c = 0; c < 4; c++)
			{
				pvMat[c * 4 + r] = 0;
				for (int k = 0; k < 4; k++)
					pvMat[c * 4 + r] += projMat[k * 4 + r] * viewMat[c * 4 + k];
			}
		float frustumPlanes[6][4];
		for (int c = 0; c < 4; c++)
		{
			float r0 = pvMat[c * 4 + 0];
			float r1 = pvMat[c * 4 + 1];
			float r2 = pvMat[c * 4 + 2];
			float r3 = pvMat[c * 4 + 3];
			frustumPlanes[0][c] = r3 + r0;
			frustumPlanes[1][c] = r3 - r0;
			frustumPlanes[2][c] = r3 + r1;
			frustumPlanes[3][c] = r3 - r1;
			frustumPlanes[4][c] = r3 + r2;
			frustumPlanes[5][c] = r3 - r2;
		}
		for (int pl = 0; pl < 6; pl++)
		{
			float len = btSqrt(frustumPlanes[pl][0] * frustumPlanes[pl][0] +
							   frustumPlanes[pl][1] * frustumPlanes[pl][1] +
							   frustumPlanes[pl][2] * frustumPlanes[pl][2]);
			if (len > 1e-8f)
				for (int c = 0; c < 4; c++)
					frustumPlanes[pl][c] /= len;
		}

		TinyRender::Matrix viewM, projM;
		for (int i = 0; i < 4; i++)
			for (int j = 0; j < 4; j++)
			{
				viewM[i][j] = viewMat[i + 4 * j];
				projM[i][j] = projMat[i + 4 * j];
			}

		for (int o = 0; o < drawObjs.size(); o++)
		{
			const BatchDrawObj& rec = drawObjs[o];
			if (rec.m_hasAABB)
			{
				bool outside = false;
				for (int pl = 0; pl < 6; pl++)
				{
					float px = (frustumPlanes[pl][0] >= 0) ? rec.m_wMax[0] : rec.m_wMin[0];
					float py = (frustumPlanes[pl][1] >= 0) ? rec.m_wMax[1] : rec.m_wMin[1];
					float pz = (frustumPlanes[pl][2] >= 0) ? rec.m_wMax[2] : rec.m_wMin[2];
					if (frustumPlanes[pl][0] * px + frustumPlanes[pl][1] * py +
							frustumPlanes[pl][2] * pz + frustumPlanes[pl][3] < 0)
					{
						outside = true;
						break;
					}
				}
				if (outside)
					continue;
			}
			TinyRender::Matrix modelM;
			for (int i = 0; i < 4; i++)
				for (int j = 0; j < 4; j++)
				{
					modelM[i][j] = rec.m_modelMat[i + 4 * j];
				}
			TinyRender::Vec3f scaling(rec.m_scaling[0], rec.m_scaling[1], rec.m_scaling[2]);
			if (rec.m_obj->m_placements.empty())
				TinyRenderer::renderObjectCameraDepthOnlyInto(*rec.m_obj, viewM, projM, modelM, scaling, zbuf, width, height);
			for (size_t p = 0; p * 12 < rec.m_obj->m_placements.size(); p++)
				TinyRenderer::renderObjectCameraDepthOnlyInto(*rec.m_obj, viewM, projM, modelM * rec.m_obj->placementMatrix(p), scaling, zbuf, width, height);
		}

		int half = height >> 1;
		for (int j = 0; j < half; j++)
		{
			unsigned long l1 = j * (unsigned long)width;
			unsigned long l2 = (height - 1 - j) * (unsigned long)width;
			for (int i = 0; i < width; i++)
			{
				float tmp = zbuf[l1 + i];
				zbuf[l1 + i] = zbuf[l2 + i];
				zbuf[l2 + i] = tmp;
			}
		}
	}

	m_data->m_batchCameraCount = numCameras;
	m_data->m_batchReadCamera = 0;
	return true;
}

void TinyRendererVisualShapeConverter::render()
{
	ATTRIBUTE_ALIGNED16(float viewMat[16]);
	ATTRIBUTE_ALIGNED16(float projMat[16]);

	m_data->m_camera.getCameraProjectionMatrix(projMat);
	m_data->m_camera.getCameraViewMatrix(viewMat);

	render(viewMat, projMat);
}

// True when two poses and scalings hold the same bits in every component a render reads.
static bool samePose(const btTransform& a, const btVector3& aScaling, const btTransform& b, const btVector3& bScaling)
{
	const size_t row = 3 * sizeof(btScalar);
	for (int r = 0; r < 3; r++)
		if (memcmp(&a.getBasis()[r][0], &b.getBasis()[r][0], row) != 0)
			return false;
	return memcmp(&a.getOrigin()[0], &b.getOrigin()[0], row) == 0 && memcmp(&aScaling[0], &bScaling[0], row) == 0;
}

void TinyRendererVisualShapeConverter::syncTransform(int shapeUniqueId, const btTransform& worldTransform, const btVector3& localScaling)
{
	TinyRendererObjectArray** renderObjPtr = m_data->m_swRenderInstances[shapeUniqueId];
	if (renderObjPtr)
	{
		TinyRendererObjectArray* renderObj = *renderObjPtr;
		if (!samePose(renderObj->m_worldTransform, renderObj->m_localScaling, worldTransform, localScaling))
			renderObj->m_raycastDirty = true;
		renderObj->m_worldTransform = worldTransform;
		renderObj->m_localScaling = localScaling;
	}
}

void TinyRendererVisualShapeConverter::render(const float viewMat[16], const float projMat[16])
{
	m_data->m_batchCameraCount = 1;
	m_data->m_batchReadCamera = 0;

	//clear the color buffer
	TGAColor clearColor;
	clearColor.bgra[0] = 255;
	clearColor.bgra[1] = 255;
	clearColor.bgra[2] = 255;
	clearColor.bgra[3] = 255;

	float near = projMat[14] / (projMat[10] - 1);
	float far = projMat[14] / (projMat[10] + 1);

	m_data->m_camera.setCameraFrustumNear(near);
	m_data->m_camera.setCameraFrustumFar(far);

	clearBuffers(clearColor);

	ATTRIBUTE_ALIGNED16(btScalar modelMat[16]);

	btVector3 lightDirWorld(-5, 200, -40);
	if (m_data->m_hasLightDirection)
	{
		lightDirWorld = m_data->m_lightDirection;
	}
	else
	{
		switch (m_data->m_upAxis)
		{
		case 1:
			lightDirWorld = btVector3(-50.f, 100, 30);
			break;
		case 2:
			lightDirWorld = btVector3(-50.f, 30, 100);
			break;
		default:
		{
		}
		};
	}

	lightDirWorld.normalize();

	btVector3 lightColor(1.0, 1.0, 1.0);
	if (m_data->m_hasLightColor)
	{
		lightColor = m_data->m_lightColor;
	}

	float lightDistance = 2.0;
	if (m_data->m_hasLightDistance)
	{
		lightDistance = m_data->m_lightDistance;
	}

	float lightAmbientCoeff = 0.6;
	if (m_data->m_hasLightAmbientCoeff)
	{
		lightAmbientCoeff = m_data->m_lightAmbientCoeff;
	}

	float lightDiffuseCoeff = 0.35;
	if (m_data->m_hasLightDiffuseCoeff)
	{
		lightDiffuseCoeff = m_data->m_lightDiffuseCoeff;
	}

	float lightSpecularCoeff = 0.05;
	if (m_data->m_hasLightSpecularCoeff)
	{
		lightSpecularCoeff = m_data->m_lightSpecularCoeff;
	}

	const bool depthOnly = (m_data->m_flags & ER_DEPTH_ONLY) != 0;
	// Thermal and the daylight model live on the ray-cast colour path; elsewhere the flags have no effect. Thermal draws
	// every pixel itself, sky included, so it takes no daylight, sun sky or painted sky.
	const bool thermal = (m_data->m_flags & ER_SWARM_THERMAL) != 0 && (m_data->m_flags & ER_SWARM_RAYCAST) != 0 && !depthOnly;
	const bool daylight = (m_data->m_flags & ER_SWARM_DAYLIGHT) != 0 && (m_data->m_flags & ER_SWARM_RAYCAST) != 0 && !depthOnly && !thermal;

	// The sun sky is computed from the light once and kept while the light stays; it also tints
	// the ambient term. Without it the tint is exactly 1, so the shading bytes are unchanged.
	// Under daylight the linear sky is built beside it, from the sun or from the sky photo.
	const SwarmSky* sunSky = 0;
	btVector3 ambientColor(1.0, 1.0, 1.0);
	// A sky photo needs its own texels, so only a texture the plugin still holds can serve as one.
	const bool hasPhoto = daylight && m_data->m_hasSkyPhoto && m_data->m_skyTextureId >= 0 && m_data->m_skyTextureId < m_data->m_textures.size() &&
						  m_data->m_textures[m_data->m_skyTextureId].textureData1 != 0;
	if (((m_data->m_flags & ER_SWARM_SKY_SUN) != 0 || hasPhoto) && !depthOnly && !thermal)
	{
		float sunDir[3], sunColor[3];
		for (int i = 0; i < 3; i++)
		{
			sunDir[i] = (float)lightDirWorld[i];
			sunColor[i] = (float)lightColor[i];
		}
		if (daylight)
		{
			SwarmSky::Photo photo;
			if (hasPhoto)
			{
				const MyTexture2& tex = m_data->m_textures[m_data->m_skyTextureId];
				photo.m_rgb = tex.textureData1;
				photo.m_width = tex.m_width;
				photo.m_height = tex.m_height;
				photo.m_yaw = m_data->m_skyYaw;
			}
			m_data->m_sunSky.prepareDaylight(sunDir, sunColor, m_data->m_hasSkyClouds, (unsigned)m_data->m_skyCloudSeed, m_data->m_upAxis,
											 hasPhoto ? &photo : 0, m_data->m_exposure);
		}
		else
			m_data->m_sunSky.prepare(sunDir, sunColor, m_data->m_hasSkyClouds, (unsigned)m_data->m_skyCloudSeed, m_data->m_upAxis);
		sunSky = &m_data->m_sunSky;
		if (!daylight)
			ambientColor.setValue(sunSky->ambientColor()[0], sunSky->ambientColor()[1], sunSky->ambientColor()[2]);
	}

	TinyRenderGlint glint;
	glint.m_enabled = (m_data->m_flags & ER_SPECULAR_GLINT) != 0 && !depthOnly;
	glint.m_upAxis = m_data->m_upAxis;
	if (sunSky)
	{
		for (int i = 0; i < 3; i++)
		{
			glint.m_skyHorizon[i] = sunSky->horizonColor()[i];
			glint.m_skyZenith[i] = sunSky->zenithColor()[i];
		}
	}
	else if (m_data->m_hasSky)
	{
		for (int i = 0; i < 3; i++)
		{
			glint.m_skyHorizon[i] = (float)m_data->m_skyHorizonColor[i];
			glint.m_skyZenith[i] = (float)m_data->m_skyZenithColor[i];
		}
	}
	const bool sky = (sunSky || m_data->m_hasSky) && !depthOnly && !thermal;
	// The ray caster paints its own sky; a build without it keeps the painted one on the warning path below.
	bool raycastSky = false;
#ifdef SWARM_RAYCAST
	raycastSky = (m_data->m_flags & ER_SWARM_RAYCAST) != 0;
#endif
	if (sky && !raycastSky)
	{
		paintSky(viewMat, projMat, sunSky, daylight);
	}

	if ((m_data->m_flags & ER_SWARM_RAYCAST) != 0)
	{
		// Depth, segmentation and colour come from the ray caster, already in output row order; a
		// pixel that hits nothing takes the sky, or keeps what clearBuffers left in it when there is none.
#ifdef SWARM_RAYCAST
		const bool noSeg = (m_data->m_flags & ER_NO_SEGMENTATION_MASK) != 0;
		const int numPixels = m_data->m_swWidth * m_data->m_swHeight;
		// The ray caster asks for the sky only where a ray meets nothing.
		SkyView skyView;
		RaycastSky background;
		background.m_sky = &skyView;
		if (sky && numPixels)
			prepareSky(m_data, viewMat, projMat, sunSky, daylight, skyView);
		// Zeroed first, padding included, so ER_SWARM_FRAME_REUSE compares the terms and nothing else.
		SwarmRaycastShading shading = SwarmRaycastShading();
		for (int i = 0; i < 3; i++)
		{
			shading.m_lightDir[i] = (float)lightDirWorld[i];
			shading.m_lightColor[i] = (float)lightColor[i];
			shading.m_ambientColor[i] = (float)ambientColor[i];
		}
		shading.m_ambientCoeff = lightAmbientCoeff;
		shading.m_diffuseCoeff = lightDiffuseCoeff;
		shading.m_specularCoeff = lightSpecularCoeff;
		shading.m_shadowLightCoeff = m_data->m_shadowLightCoeff;
		shading.m_shadow = m_data->m_hasShadow;
		shading.m_shadowMap = (m_data->m_flags & ER_SWARM_SHADOW_MAP) != 0;
		shading.m_leafNoShadow = (m_data->m_flags & ER_SWARM_LEAF_NO_SHADOW) != 0;
		shading.m_moverShadow = (m_data->m_flags & ER_SWARM_MOVER_SHADOW) != 0;
		shading.m_textureFilter = (m_data->m_flags & ER_TEXTURE_FILTER) != 0;
		shading.m_edgeAntialias = (m_data->m_flags & ER_EDGE_ANTIALIAS) != 0;
		shading.m_edgeOutline = (m_data->m_flags & ER_SWARM_EDGE_OUTLINE) != 0;
		shading.m_creaseFill = (m_data->m_flags & ER_SWARM_CREASE_FILL) != 0;
		shading.m_raster = (m_data->m_flags & ER_SWARM_RASTER) != 0;
		shading.m_veilMap = (m_data->m_flags & ER_SWARM_VEIL_MAP) != 0;
		shading.m_linearLight = (m_data->m_flags & ER_SWARM_LINEAR_LIGHT) != 0;
		shading.m_daylight = daylight;
		shading.m_sky = (daylight && sunSky && sunSky->daylightBuilt()) ? sunSky : 0;
		shading.m_exposure = m_data->m_exposure;
		shading.m_hazeDistance = m_data->m_hazeDistance;
		shading.m_shadowCoreRadius = m_data->m_shadowCoreRadius;
		shading.m_glint.m_enabled = glint.m_enabled;
		shading.m_glint.m_upAxis = glint.m_upAxis;
		for (int i = 0; i < 3; i++)
		{
			shading.m_glint.m_skyHorizon[i] = glint.m_skyHorizon[i];
			shading.m_glint.m_skyZenith[i] = glint.m_skyZenith[i];
		}
		shading.m_thermal = thermal;
		shading.m_airTemperature = m_data->m_airTemperature;
		shading.m_skyTemperature = m_data->m_skyTemperature;
		shading.m_thermalSeed = (unsigned int)m_data->m_thermalSeed;
		m_data->fillLowLight(shading, depthOnly || thermal);
		SwarmRaycast::Target target;
		target.m_view = viewMat;
		target.m_depth = numPixels ? &m_data->m_depthBuffer[0] : 0;
		target.m_seg = (noSeg || !numPixels) ? 0 : &m_data->m_segmentationMaskBuffer[0];
		target.m_rgb = (depthOnly || !numPixels) ? 0 : m_data->m_rgbColorBuffer.buffer();
		target.m_background = (sky && numPixels) ? &background : 0;
		// ER_SWARM_FRAME_REUSE: what the frame reads beyond camera, shading and scene, which a reused frame must match too.
		struct ReuseKey
		{
			unsigned long long m_pictureRevision;
			double m_skyHorizon[3];
			double m_skyZenith[3];
			float m_skyYaw;
			int m_flags;
			int m_upAxis;
			int m_hasSky;
			int m_hasSkyClouds;
			int m_skyCloudSeed;
			int m_hasPhoto;
			int m_skyTextureId;
			int m_sunSky;
		} reuse;
		memset(&reuse, 0, sizeof(reuse));
		reuse.m_pictureRevision = m_data->m_pictureRevision;
		for (int i = 0; i < 3; i++)
		{
			reuse.m_skyHorizon[i] = m_data->m_skyHorizonColor[i];
			reuse.m_skyZenith[i] = m_data->m_skyZenithColor[i];
		}
		reuse.m_skyYaw = m_data->m_skyYaw;
		reuse.m_flags = m_data->m_flags;
		reuse.m_upAxis = m_data->m_upAxis;
		reuse.m_hasSky = m_data->m_hasSky;
		reuse.m_hasSkyClouds = m_data->m_hasSkyClouds;
		reuse.m_skyCloudSeed = m_data->m_skyCloudSeed;
		reuse.m_hasPhoto = hasPhoto;
		reuse.m_skyTextureId = m_data->m_skyTextureId;
		reuse.m_sunSky = sunSky != 0;
		const bool reuseAsked = (m_data->m_flags & ER_SWARM_FRAME_REUSE) != 0;
		m_data->syncRaycast(shading.m_moverShadow).render(&target, 1, projMat, m_data->m_swWidth, m_data->m_swHeight,
									 (depthOnly || !numPixels) ? 0 : &shading,
									 b3GetSwarmRenderThreads(), (m_data->m_flags & ER_ALPHA_CUTOUT) != 0,
									 reuseAsked ? &reuse : 0, reuseAsked ? sizeof(reuse) : 0);
#else
		b3Warning("ER_SWARM_RAYCAST requested but this build has no ray-cast backend");
#endif
		return;
	}

	if (m_data->m_hasShadow && !depthOnly)
	{
		for (int n = 0; n < m_data->m_swRenderInstances.size(); n++)
		{
			TinyRendererObjectArray** visualArrayPtr = m_data->m_swRenderInstances.getAtIndex(n);
			if (0 == visualArrayPtr)
				continue;  //can this ever happen?
			TinyRendererObjectArray* visualArray = *visualArrayPtr;

			for (int v = 0; v < visualArray->m_renderObjects.size(); v++)
			{
				TinyRenderObjectData* renderObj = visualArray->m_renderObjects[v];

				//sync the object transform
				const btTransform& tr = visualArray->m_worldTransform;
				tr.getOpenGLMatrix(modelMat);

				for (int i = 0; i < 4; i++)
				{
					for (int j = 0; j < 4; j++)
					{
						renderObj->m_projectionMatrix[i][j] = projMat[i + 4 * j];
						renderObj->m_modelMatrix[i][j] = modelMat[i + 4 * j];
						renderObj->m_viewMatrix[i][j] = viewMat[i + 4 * j];
					}
				}
				renderObj->m_localScaling = visualArray->m_localScaling;
				renderObj->applyMeshTransform();
				renderObj->m_lightDirWorld = lightDirWorld;
				renderObj->m_lightColor = lightColor;
				renderObj->m_lightDistance = lightDistance;
				renderObj->m_lightAmbientCoeff = lightAmbientCoeff;
				renderObj->m_lightAmbientColor = ambientColor;
				renderObj->m_lightDiffuseCoeff = lightDiffuseCoeff;
				renderObj->m_lightSpecularCoeff = lightSpecularCoeff;
				drawPlacements(*renderObj, TinyRenderer::renderObjectDepth);
			}
		}
	}

	// Frustum culling: extract 6 world-space planes from P*V
	float pvMat[16];
	for (int r = 0; r < 4; r++)
		for (int c = 0; c < 4; c++)
		{
			pvMat[c * 4 + r] = 0;
			for (int k = 0; k < 4; k++)
				pvMat[c * 4 + r] += projMat[k * 4 + r] * viewMat[c * 4 + k];
		}
	float frustumPlanes[6][4];
	for (int c = 0; c < 4; c++)
	{
		float r0 = pvMat[c * 4 + 0];
		float r1 = pvMat[c * 4 + 1];
		float r2 = pvMat[c * 4 + 2];
		float r3 = pvMat[c * 4 + 3];
		frustumPlanes[0][c] = r3 + r0;
		frustumPlanes[1][c] = r3 - r0;
		frustumPlanes[2][c] = r3 + r1;
		frustumPlanes[3][c] = r3 - r1;
		frustumPlanes[4][c] = r3 + r2;
		frustumPlanes[5][c] = r3 - r2;
	}
	for (int pl = 0; pl < 6; pl++)
	{
		float len = btSqrt(frustumPlanes[pl][0] * frustumPlanes[pl][0] +
		                    frustumPlanes[pl][1] * frustumPlanes[pl][1] +
		                    frustumPlanes[pl][2] * frustumPlanes[pl][2]);
		if (len > 1e-8f)
			for (int c = 0; c < 4; c++)
				frustumPlanes[pl][c] /= len;
	}

	for (int n = 0; n < m_data->m_swRenderInstances.size(); n++)
	{
		TinyRendererObjectArray** visualArrayPtr = m_data->m_swRenderInstances.getAtIndex(n);
		if (0 == visualArrayPtr)
			continue;
		TinyRendererObjectArray* visualArray = *visualArrayPtr;

		for (int v = 0; v < visualArray->m_renderObjects.size(); v++)
		{
			TinyRenderObjectData* renderObj = visualArray->m_renderObjects[v];

			const btTransform& tr = visualArray->m_worldTransform;
			tr.getOpenGLMatrix(modelMat);

			if (renderObj->m_hasLocalAABB && !renderObj->m_renderInstanced)
			{
				const btVector3& ls = visualArray->m_localScaling;
				btVector3 sMin, sMax;
				for (int ax = 0; ax < 3; ax++)
				{
					float lo = renderObj->m_localAABBMin[ax] * ls[ax];
					float hi = renderObj->m_localAABBMax[ax] * ls[ax];
					sMin[ax] = btMin(lo, hi);
					sMax[ax] = btMax(lo, hi);
				}
				btVector3 wMin, wMax;
				for (int i = 0; i < 3; i++)
				{
					wMin[i] = modelMat[12 + i];
					wMax[i] = modelMat[12 + i];
					for (int j = 0; j < 3; j++)
					{
						float a = modelMat[j * 4 + i] * sMin[j];
						float b = modelMat[j * 4 + i] * sMax[j];
						wMin[i] += btMin(a, b);
						wMax[i] += btMax(a, b);
					}
				}
				bool outside = false;
				for (int pl = 0; pl < 6; pl++)
				{
					float px = (frustumPlanes[pl][0] >= 0) ? wMax[0] : wMin[0];
					float py = (frustumPlanes[pl][1] >= 0) ? wMax[1] : wMin[1];
					float pz = (frustumPlanes[pl][2] >= 0) ? wMax[2] : wMin[2];
					if (frustumPlanes[pl][0] * px + frustumPlanes[pl][1] * py +
					    frustumPlanes[pl][2] * pz + frustumPlanes[pl][3] < 0)
					{
						outside = true;
						break;
					}
				}
				if (outside)
					continue;
			}

			for (int i = 0; i < 4; i++)
			{
				for (int j = 0; j < 4; j++)
				{
					renderObj->m_projectionMatrix[i][j] = projMat[i + 4 * j];
					renderObj->m_modelMatrix[i][j] = modelMat[i + 4 * j];
					renderObj->m_viewMatrix[i][j] = viewMat[i + 4 * j];
				}
			}
			renderObj->m_localScaling = visualArray->m_localScaling;
			renderObj->applyMeshTransform();
			renderObj->m_lightDirWorld = lightDirWorld;
			renderObj->m_lightColor = lightColor;
			renderObj->m_lightDistance = lightDistance;
			renderObj->m_lightAmbientCoeff = lightAmbientCoeff;
			renderObj->m_lightAmbientColor = ambientColor;
			renderObj->m_lightDiffuseCoeff = lightDiffuseCoeff;
			renderObj->m_lightSpecularCoeff = lightSpecularCoeff;

			if (depthOnly)
			{
				b3AlignedObjectArray<int>* savedSegPtr = renderObj->m_segmentationMaskBufferPtr;
				if ((m_data->m_flags & ER_NO_SEGMENTATION_MASK) != 0)
				{
					renderObj->m_segmentationMaskBufferPtr = 0;
				}
				drawPlacements(*renderObj, TinyRenderer::renderObjectCameraDepthOnly);
				renderObj->m_segmentationMaskBufferPtr = savedSegPtr;
			}
			else
			{
				renderObj->m_textureFilter = (m_data->m_flags & ER_TEXTURE_FILTER) != 0;
				renderObj->m_glint = glint;
				drawPlacements(*renderObj, TinyRenderer::renderObject);
			}
		}
	}

	if (!depthOnly)
	{
		m_data->m_rgbColorBuffer.flip_vertically();
	}

	{
		const bool noSeg = (m_data->m_flags & ER_NO_SEGMENTATION_MASK) != 0;
		int half = m_data->m_swHeight >> 1;
		for (int j = 0; j < half; j++)
		{
			unsigned long l1 = j * m_data->m_swWidth;
			unsigned long l2 = (m_data->m_swHeight - 1 - j) * m_data->m_swWidth;
			for (int i = 0; i < m_data->m_swWidth; i++)
			{
				btSwap(m_data->m_depthBuffer[l1 + i], m_data->m_depthBuffer[l2 + i]);
				if (!depthOnly)
				{
					btSwap(m_data->m_shadowBuffer[l1 + i], m_data->m_shadowBuffer[l2 + i]);
				}
				if (!noSeg)
				{
					btSwap(m_data->m_segmentationMaskBuffer[l1 + i], m_data->m_segmentationMaskBuffer[l2 + i]);
				}
			}
		}
	}
}

void TinyRendererVisualShapeConverter::getWidthAndHeight(int& width, int& height)
{
	width = m_data->m_swWidth;
	height = m_data->m_swHeight;
}

void TinyRendererVisualShapeConverter::setWidthAndHeight(int width, int height)
{
	m_data->m_swWidth = width;
	m_data->m_swHeight = height;

	m_data->m_depthBuffer.resize(m_data->m_swWidth * m_data->m_swHeight);
	m_data->m_shadowBuffer.resize(m_data->m_swWidth * m_data->m_swHeight);
	m_data->m_segmentationMaskBuffer.resize(m_data->m_swWidth * m_data->m_swHeight);
	// Every frame writes each colour pixel before it is read, so a buffer of the right size is kept.
	if (m_data->m_rgbColorBuffer.get_width() != width || m_data->m_rgbColorBuffer.get_height() != height)
		m_data->m_rgbColorBuffer = TGAImage(width, height, TGAImage::RGB);
}

void TinyRendererVisualShapeConverter::copyCameraImageData(unsigned char* pixelsRGBA, int rgbaBufferSizeInPixels,
	float* depthBuffer, int depthBufferSizeInPixels,
	int* segmentationMaskBuffer, int segmentationMaskSizeInPixels,
	int startPixelIndex, int* widthPtr, int* heightPtr, int* numPixelsCopied)
{
	int w = m_data->m_rgbColorBuffer.get_width();
	int h = m_data->m_rgbColorBuffer.get_height();

	if (numPixelsCopied)
		*numPixelsCopied = 0;

	if (widthPtr)
		*widthPtr = w;

	if (heightPtr)
		*heightPtr = h;

	int numTotalPixels = w * h;
	int numRemainingPixels = numTotalPixels - startPixelIndex;
	int numBytesPerPixel = 4;  //RGBA
	int numRequestedPixels = btMin(rgbaBufferSizeInPixels, numRemainingPixels);
	if (numRequestedPixels)
	{
		const bool depthOnly = (m_data->m_flags & ER_DEPTH_ONLY) != 0;

		if (depthBuffer)
		{
			const float farPlane = m_data->m_camera.getCameraFrustumFar();
			const float nearPlane = m_data->m_camera.getCameraFrustumNear();
			const float* srcBase =
				(m_data->m_batchCameraCount > 1 &&
				 m_data->m_batchReadCamera >= 0 &&
				 m_data->m_batchReadCamera < m_data->m_batchDepthBuffers.size())
					? &m_data->m_batchDepthBuffers[m_data->m_batchReadCamera][0]
					: &m_data->m_depthBuffer[0];
			const float* src = srcBase + startPixelIndex;
			const int renderThreads = b3GetSwarmRenderThreads();

#pragma omp parallel for num_threads(renderThreads) if(renderThreads > 1 && numRequestedPixels > 65536)
			for (int i = 0; i < numRequestedPixels; i++)
			{
				// TinyRenderer returns clip coordinates, transform to eye coordinates first
				float z_c = -src[i];
				depthBuffer[i] = farPlane * (nearPlane + z_c) / (2. * farPlane * nearPlane + farPlane * z_c - nearPlane * z_c);
			}
		}

		if (segmentationMaskBuffer)
		{
			const int* src = &m_data->m_segmentationMaskBuffer[startPixelIndex];
			const bool objectOnly = (m_data->m_flags & ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX) == 0;
			for (int i = 0; i < numRequestedPixels; i++)
			{
				int segMask = src[i];
				if (objectOnly)
				{
					//if we don't explicitly request link index, clear it out
					//object index are the lower 24bits
					if (segMask >= 0)
					{
						segMask &= ((1 << 24) - 1);
					}
				}
				segmentationMaskBuffer[i] = segMask;
			}
		}

		// In depth-only mode nothing was shaded, so the color buffer holds no image.
		if (pixelsRGBA && !depthOnly)
		{
			const unsigned char* rgb = m_data->m_rgbColorBuffer.buffer() + (size_t)startPixelIndex * 3;
			for (int i = 0; i < numRequestedPixels; i++)
			{
				pixelsRGBA[i * numBytesPerPixel] = rgb[i * 3 + 0];
				pixelsRGBA[i * numBytesPerPixel + 1] = rgb[i * 3 + 1];
				pixelsRGBA[i * numBytesPerPixel + 2] = rgb[i * 3 + 2];
				pixelsRGBA[i * numBytesPerPixel + 3] = 255;
			}
		}

		if (numPixelsCopied)
			*numPixelsCopied = numRequestedPixels;
	}
}

int TinyRendererVisualShapeConverter::updateVisualShapeVertices(int bodyUniqueId, int linkIndex, const double* positions, int numVertices)
{
	m_data->m_pictureRevision++;
	int updated = 0;
	if (!positions || numVertices <= 0)
		return 0;
	for (int i = 0; i < m_data->m_swRenderInstances.size(); i++)
	{
		TinyRendererObjectArray** ptrptr = m_data->m_swRenderInstances.getAtIndex(i);
		if (!ptrptr || !*ptrptr)
			continue;
		TinyRendererObjectArray* visuals = *ptrptr;
		if ((visuals->m_objectUniqueId != bodyUniqueId) || (visuals->m_linkIndex != linkIndex))
			continue;
		for (int q = 0; q < visuals->m_renderObjects.size(); q++)
		{
			TinyRenderObjectData* renderObj = visuals->m_renderObjects[q];
			TinyRender::Model* model = renderObj->m_model;
			if (!model || model->nverts() != numVertices)
				continue;
			// The first write copies a mesh shared with another body, so each body deforms alone.
			TinyRender::Vec3f* verts = model->readWriteVertices();
			if (!verts)
				continue;
			for (int v = 0; v < numVertices; v++)
			{
				verts[v].x = (float)positions[v * 3 + 0];
				verts[v].y = (float)positions[v * 3 + 1];
				verts[v].z = (float)positions[v * 3 + 2];
			}
			model->recomputeNormals();
			renderObj->computeLocalAABB();
			visuals->m_raycastDirty = true;
#ifdef SWARM_RAYCAST
			if (m_data->m_raycast && m_data->m_raycast->meshChanged(renderObj))
				m_data->m_raycastSyncAll = true;
#endif
			updated++;
		}
	}
	return updated;
}

void TinyRendererVisualShapeConverter::removeVisualShape(int shapeUniqueId)
{
	m_data->m_pictureRevision++;
	TinyRendererObjectArray** ptrptr = m_data->m_swRenderInstances[shapeUniqueId];
	if (ptrptr && *ptrptr)
	{
		TinyRendererObjectArray* ptr = *ptrptr;
		if (ptr)
		{
			m_data->m_visualShapesMap.remove(ptr->m_objectUniqueId);
			for (int o = 0; o < ptr->m_renderObjects.size(); o++)
			{
#ifdef SWARM_RAYCAST
				if (m_data->m_raycast)
					m_data->m_raycast->removeObject(ptr->m_renderObjects[o]);
#endif
				delete ptr->m_renderObjects[o];
			}
		}
		delete ptr;
		m_data->m_swRenderInstances.remove(shapeUniqueId);
	}
}

void TinyRendererVisualShapeConverter::resetAll()
{
	m_data->m_pictureRevision++;
#ifdef SWARM_RAYCAST
	if (m_data->m_raycast)
		m_data->m_raycast->removeAll();
#endif

	for (int i = 0; i < m_data->m_swRenderInstances.size(); i++)
	{
		TinyRendererObjectArray** ptrptr = m_data->m_swRenderInstances.getAtIndex(i);
		if (ptrptr && *ptrptr)
		{
			TinyRendererObjectArray* ptr = *ptrptr;
			if (ptr)
			{
				for (int o = 0; o < ptr->m_renderObjects.size(); o++)
				{
					delete ptr->m_renderObjects[o];
				}
			}
			delete ptr;
		}
	}

	for (std::map<std::string, InstancedPrototype>::iterator it = m_data->m_instancedPrototypes.begin(); it != m_data->m_instancedPrototypes.end(); ++it)
		for (size_t m = 0; m < it->second.m_models.size(); m++)
			delete it->second.m_models[m];
	m_data->m_instancedPrototypes.clear();

	// A photo sky reads the texture bytes freed below; a later texture may land at the same address.
	m_data->m_sunSky.forgetPhoto();
	for (int i = 0; i < m_data->m_textures.size(); i++)
	{
		// A named texture is pinned, so the renderer's copy outlives this world and the loader keeps handing out its name.
		if (!m_data->m_textures[i].m_name.empty())
			TinyRender::releaseSharedTexture(m_data->m_textures[i].m_name.c_str());
		if (!m_data->m_textures[i].m_isCached)
		{
			free(m_data->m_textures[i].textureData1);
			free(m_data->m_textures[i].m_alpha);
		}
	}
	m_data->m_textures.clear();
	m_data->m_swRenderInstances.clear();
	m_data->m_visualShapesMap.clear();
}

void TinyRendererVisualShapeConverter::changeShapeTexture(int bodyUniqueId, int jointIndex, int shapeIndex, int textureUniqueId)
{
	m_data->m_pictureRevision++;
	btAssert(textureUniqueId < m_data->m_textures.size());
	if (textureUniqueId >= -1 && textureUniqueId < m_data->m_textures.size())
	{
		for (int n = 0; n < m_data->m_swRenderInstances.size(); n++)
		{
			TinyRendererObjectArray** visualArrayPtr = m_data->m_swRenderInstances.getAtIndex(n);
			if (0 == visualArrayPtr)
				continue;  //can this ever happen?
			TinyRendererObjectArray* visualArray = *visualArrayPtr;

			if (visualArray->m_objectUniqueId == bodyUniqueId && visualArray->m_linkIndex == jointIndex)
			{
				visualArray->m_raycastDirty = true;
				for (int v = 0; v < visualArray->m_renderObjects.size(); v++)
				{
					TinyRenderObjectData* renderObj = visualArray->m_renderObjects[v];

					if ((shapeIndex < 0) || (shapeIndex == v))
					{
						if (textureUniqueId >= 0)
						{
							const MyTexture2& tex = m_data->m_textures[textureUniqueId];
							renderObj->m_textureRevision++;
							renderObj->m_model->setDiffuseTextureFromData(tex.textureData1, tex.m_width, tex.m_height, tex.m_alpha, tex.m_name.c_str());
						}
						else
						{
							renderObj->m_textureRevision++;
							renderObj->m_model->setDiffuseTextureFromData(0, 0, 0);
						}
					}
				}
			}
		}
	}
}

void TinyRendererVisualShapeConverter::changeThermal(int bodyUniqueId, int linkIndex, int shapeIndex, int fields, float temperature, float emissivity,
													 int textureUniqueId, float low, float high, const float passive[/*4*/], const float ground[/*8*/])
{
	m_data->m_pictureRevision++;
	// A heat map reads the texels the plugin keeps for a loaded texture; one handed over to a mesh has none left here.
	const unsigned char* heatTexels = 0;
	int heatWidth = 0, heatHeight = 0;
	if ((fields & THERMAL_FIELD_HEAT_MAP) && textureUniqueId >= 0)
	{
		if (textureUniqueId < m_data->m_textures.size() && m_data->m_textures[textureUniqueId].textureData1)
		{
			heatTexels = m_data->m_textures[textureUniqueId].textureData1;
			heatWidth = m_data->m_textures[textureUniqueId].m_width;
			heatHeight = m_data->m_textures[textureUniqueId].m_height;
		}
		else
			b3Warning("changeVisualShape: the heat map texture %d has no texels to read", textureUniqueId);
	}
	for (int n = 0; n < m_data->m_swRenderInstances.size(); n++)
	{
		TinyRendererObjectArray** visualArrayPtr = m_data->m_swRenderInstances.getAtIndex(n);
		if (!visualArrayPtr || !*visualArrayPtr)
			continue;
		TinyRendererObjectArray* visualArray = *visualArrayPtr;
		if (visualArray->m_objectUniqueId != bodyUniqueId || visualArray->m_linkIndex != linkIndex)
			continue;
		for (int v = 0; v < visualArray->m_renderObjects.size(); v++)
		{
			if (shapeIndex >= 0 && shapeIndex != v)
				continue;
			TinyRenderThermal& thermal = visualArray->m_renderObjects[v]->m_thermal;
			if (fields & THERMAL_FIELD_TEMPERATURE)
			{
				thermal.m_hasTemperature = temperature == temperature;
				thermal.m_temperature = thermal.m_hasTemperature ? temperature : 0.f;
			}
			// Above 1 a surface would reflect a negative share of its surroundings; a negative value keeps the default.
			if (fields & THERMAL_FIELD_EMISSIVITY)
				thermal.m_emissivity = emissivity > 1.0f ? 1.0f : emissivity;
			if (fields & THERMAL_FIELD_HEAT_MAP)
			{
				thermal.m_heatTexels = heatTexels;
				thermal.m_heatWidth = heatWidth;
				thermal.m_heatHeight = heatHeight;
				thermal.m_heatLow = low;
				thermal.m_heatHigh = high;
			}
			// A footprint of one texel or less reads the texture as the pixel sees it, the default.
			if (fields & THERMAL_FIELD_PASSIVE)
			{
				thermal.m_passiveDetail = passive[0];
				thermal.m_passiveReference = passive[1];
				thermal.m_passiveFootprint = passive[2] > 1.0f ? passive[2] : 0.f;
				thermal.m_passiveSun = passive[3];
			}
			if (fields & THERMAL_FIELD_GROUND)
				SwarmGround::prepare(ground, thermal);
		}
	}
}

int TinyRendererVisualShapeConverter::registerTexture(unsigned char* texels, int width, int height)
{
	m_data->m_pictureRevision++;
	MyTexture2 texData;
	texData.m_width = width;
	texData.m_height = height;
	texData.textureData1 = texels;
	texData.m_alpha = 0;
	texData.m_isCached = true;
	m_data->m_textures.push_back(texData);
	return m_data->m_textures.size() - 1;
}

int TinyRendererVisualShapeConverter::loadTextureFile(const char* filename, struct CommonFileIOInterface* fileIO)
{
	m_data->m_pictureRevision++;
	B3_PROFILE("loadTextureFile");
	int width, height, n;
	unsigned char* image = 0;
	unsigned char* alpha = 0;
	if (fileIO)
	{
		b3AlignedObjectArray<char> buffer;
		buffer.reserve(1024);
		int fileId = fileIO->fileOpen(filename, "rb");
		if (fileId >= 0)
		{
			int size = fileIO->getFileSize(fileId);
			if (size > 0)
			{
				buffer.resize(size);
				int actual = fileIO->fileRead(fileId, &buffer[0], size);
				if (actual != size)
				{
					b3Warning("image filesize mismatch!\n");
					buffer.resize(0);
				}
			}
			fileIO->fileClose(fileId);
		}
		if (buffer.size())
		{
			image = stbi_load_from_memory((const unsigned char*)&buffer[0], buffer.size(), &width, &height, &n, 3);
			if (image)
				alpha = b3ImportMeshUtility::loadTextureAlpha((const unsigned char*)&buffer[0], buffer.size(), width, height);
		}
	}
	else
	{
		image = stbi_load(filename, &width, &height, &n, 3);
	}

	if (image && (width >= 0) && (height >= 0))
	{
		MyTexture2 texData;
		texData.m_width = width;
		texData.m_height = height;
		texData.textureData1 = image;
		texData.m_alpha = alpha;
		texData.m_isCached = false;
		m_data->m_textures.push_back(texData);
		return m_data->m_textures.size() - 1;
	}
	return -1;
}
