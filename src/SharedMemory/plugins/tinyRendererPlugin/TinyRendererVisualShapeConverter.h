#ifndef TINY_RENDERER_VISUAL_SHAPE_CONVERTER_H
#define TINY_RENDERER_VISUAL_SHAPE_CONVERTER_H

#include "../../../../examples/Importers/ImportURDFDemo/UrdfRenderingInterface.h"

struct TinyRendererVisualShapeConverter : public UrdfRenderingInterface
{
	struct TinyRendererVisualShapeConverterInternalData* m_data;

	TinyRendererVisualShapeConverter();

	virtual ~TinyRendererVisualShapeConverter();

	virtual int convertVisualShapes(int linkIndex, const char* pathPrefix, const btTransform& localInertiaFrame, const UrdfLink* linkPtr, const UrdfModel* model, int orgGraphicsUniqueId, int bodyUniqueId, struct CommonFileIOInterface* fileIO);

	//returns a shapeUniqueId
	virtual int registerShapeAndInstance(const b3VisualShapeData& visualShape, const float* vertices, int numvertices, const int* indices, int numIndices, int primitiveType, int textureId, int orgGraphicsUniqueId, int bodyUniqueId, int linkIndex);

	virtual void updateShape(int shapeUniqueId, const btVector3* vertices, int numVertices, const btVector3* normals, int numNormals);

	virtual int updateVisualShapeVertices(int bodyUniqueId, int linkIndex, const double* positions, int numVertices);

	virtual void removeVisualShape(int shapeUniqueId);

	virtual int getNumVisualShapes(int bodyUniqueId);

	virtual int getVisualShapesData(int bodyUniqueId, int shapeIndex, struct b3VisualShapeData* shapeData);

	virtual void changeRGBAColor(int bodyUniqueId, int linkIndex, int shapeIndex, const double rgbaColor[4]);

	virtual void changeSpecularColor(int bodyUniqueId, int linkIndex, int shapeIndex, const double specularColor[3]);

	virtual void changeInstanceFlags(int bodyUniqueId, int linkIndex, int shapeIndex, int flags);

	virtual void changeShapeTexture(int bodyUniqueId, int linkIndex, int shapeIndex, int textureUniqueId);

	virtual void changeThermal(int bodyUniqueId, int linkIndex, int shapeIndex, int fields, float temperature, float emissivity,
							   int textureUniqueId, float low, float high, const float passive[/*4*/], const float ground[/*8*/]);

	virtual void setUpAxis(int axis);

	virtual void resetCamera(float camDist, float yaw, float pitch, float camPosX, float camPosY, float camPosZ);

	virtual void clearBuffers(struct TGAColor& clearColor);
	void paintSky(const float viewMat[16], const float projMat[16], const class SwarmSky* sunSky, bool daylight);

	virtual void resetAll();

	virtual void getWidthAndHeight(int& width, int& height);
	virtual void setWidthAndHeight(int width, int height);
	virtual void setLightDirection(float x, float y, float z);
	virtual void setLightColor(float x, float y, float z);
	virtual void setSkyColor(bool enabled, const float horizonColor[3], const float zenithColor[3]);
	virtual void setSkyClouds(bool enabled, int seed);
	virtual void setLightDistance(float dist);
	virtual void setLightAmbientCoeff(float ambientCoeff);
	virtual void setLightDiffuseCoeff(float diffuseCoeff);
	virtual void setLightSpecularCoeff(float specularCoeff);
	virtual void setShadowLightCoeff(float shadowLightCoeff);
	virtual void setExposure(float exposure);
	virtual void setHazeDistance(float hazeDistance);
	virtual void setSkyPhoto(bool enabled, int textureUniqueId, float yawDegrees);
	virtual void setShadowCoreRadius(float radius);
	virtual void setAirTemperature(float celsius);
	virtual void setSkyTemperature(float celsius);
	virtual void setThermalSeed(int seed);
	virtual void setSensorPhotons(float photons);
	virtual void setSensorReadNoise(float electrons);
	virtual void setSensorGainCap(float gainCap);
	virtual void setSensorSeed(int seed);
	virtual void setSpotLight(bool enabled, const float spot[9]);
	virtual void setShadow(bool hasShadow);
	virtual void setFlags(int flags);

	virtual void copyCameraImageData(unsigned char* pixelsRGBA, int rgbaBufferSizeInPixels, float* depthBuffer, int depthBufferSizeInPixels, int* segmentationMaskBuffer, int segmentationMaskSizeInPixels, int startPixelIndex, int* widthPtr, int* heightPtr, int* numPixelsCopied);

	virtual void render();
	virtual void render(const float viewMat[16], const float projMat[16]);
	virtual bool renderDepthBatch(const float* viewMatrices, int numCameras, const float projMat[16], bool forceRender);
	virtual void setBatchReadCamera(int camIndex);

	virtual int loadTextureFile(const char* filename, struct CommonFileIOInterface* fileIO);
	virtual int registerTexture(unsigned char* texels, int width, int height);

	virtual void syncTransform(int shapeUniqueId, const class btTransform& worldTransform, const class btVector3& localScaling);
};

#endif  //TINY_RENDERER_VISUAL_SHAPE_CONVERTER_H
