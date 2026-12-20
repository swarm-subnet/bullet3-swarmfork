#ifndef URDF_RENDERING_INTERFACE_H
#define URDF_RENDERING_INTERFACE_H

///UrdfLink and UrdfModel are the main URDF structures to define a robot
struct UrdfLink;
struct UrdfModel;
///btTransform is a position and 3x3 matrix, as defined in Bullet/src/LinearMath/btTransform
class btTransform;
class btVector3;

///UrdfRenderingInterface is a simple rendering interface, mainly for URDF-based robots.
///There is an implementation in
///bullet3\examples\SharedMemory\plugins\tinyRendererPlugin\TinyRendererVisualShapeConverter.cpp
struct UrdfRenderingInterface
{
	virtual ~UrdfRenderingInterface() {}
	///given a URDF link, convert all visual shapes into internal renderer (loading graphics meshes, textures etc)
	///use the visualShapeUniqueId as a unique identifier to synchronize the world transform and to remove the visual shape.
	virtual int convertVisualShapes(int linkIndex, const char* pathPrefix, const btTransform& localInertiaFrame, const UrdfLink* linkPtr, const UrdfModel* model, int visualShapeUniqueId, int bodyUniqueId, struct CommonFileIOInterface* fileIO) = 0;

	virtual int registerShapeAndInstance(const struct b3VisualShapeData& visualShape, const float* vertices, int numvertices, const int* indices, int numIndices, int primitiveType, int textureId, int orgGraphicsUniqueId, int bodyUniqueId, int linkIndex)=0;

	virtual void updateShape(int shapeUniqueId, const btVector3* vertices, int numVertices, const btVector3* normals, int numNormals) = 0;

	///rewrite the vertex positions of a body's visual mesh in place, keeping its faces, uvs and texture; normals are
	///rebuilt from the new positions. Returns how many meshes were rewritten, so a caller can tell a miss from a hit.
	virtual int updateVisualShapeVertices(int bodyUniqueId, int linkIndex, const double* positions, int numVertices) { return 0; }

	///remove a visual shapes, based on the shape unique id (shapeUid)
	virtual void removeVisualShape(int collisionObjectUid) = 0;

	///update the world transform + scaling of the visual shape, using the shapeUid
	virtual void syncTransform(int collisionObjectUid, const class btTransform& worldTransform, const class btVector3& localScaling) = 0;

	///return the number of visual shapes, for a particular body unique id
	virtual int getNumVisualShapes(int bodyUniqueId) = 0;

	///return the visual shape information, for a particular body unique id and 'shape index'
	virtual int getVisualShapesData(int bodyUniqueId, int shapeIndex, struct b3VisualShapeData* shapeData) = 0;

	///change the RGBA color for some visual shape.
	virtual void changeRGBAColor(int bodyUniqueId, int linkIndex, int shapeIndex, const double rgbaColor[4]) = 0;

	///change the specular color for some visual shape; renderers without a use for it keep the default
	virtual void changeSpecularColor(int bodyUniqueId, int linkIndex, int shapeIndex, const double specularColor[3]) {}

	///ER_SWARM_THERMAL: change the fields of a visual shape that `fields` names (the THERMAL_FIELD_ bits): a temperature
	///in degrees Celsius, NaN making the surface passive again; an emissivity, below zero for the default; a heat map
	///texture whose red byte runs from low to high degrees, -1 removing it; and how a passive surface reads: the degrees
	///per unit of luminance its texture shows, the luminance that is measured against (below zero: the texture's own
	///mean), the least width in texels the texture is read at, and the degrees a full sun warms a black surface by; and
	///the ground structure a passive surface draws (THERMAL_FIELD_GROUND, SwarmGround.h)
	virtual void changeThermal(int bodyUniqueId, int linkIndex, int shapeIndex, int fields, float temperature, float emissivity,
							   int textureUniqueId, float low, float high, const float passive[/*4*/], const float ground[/*8*/]) {}

	//change the instance flags, double-sided rendering
	virtual void changeInstanceFlags(int bodyUniqueId, int linkIndex, int shapeIndex, int flags) = 0;

	///select a given texture for some visual shape.
	virtual void changeShapeTexture(int objectUniqueId, int linkIndex, int shapeIndex, int textureUniqueId) = 0;

	///pick the up-axis, either Y (1) or Z (2)
	virtual void setUpAxis(int axis) = 0;

	///compute the view matrix based on those parameters
	virtual void resetCamera(float camDist, float yaw, float pitch, float camPosX, float camPosY, float camPosZ) = 0;

	///clear the render buffer with a particular color.
	virtual void clearBuffers(struct TGAColor& clearColor) = 0;

	///remove all visual shapes.
	virtual void resetAll() = 0;

	///return the frame buffer width and height for the renderer
	virtual void getWidthAndHeight(int& width, int& height) = 0;

	///set the frame buffer width and height for the renderer
	virtual void setWidthAndHeight(int width, int height) = 0;

	///set the light direction, in world coordinates
	virtual void setLightDirection(float x, float y, float z) = 0;

	///set the ambient light color, in world coordinates
	virtual void setLightColor(float x, float y, float z) = 0;

	///paint a horizon-to-zenith sky where nothing is drawn, for this render only; disabled means the plain clear colour
	virtual void setSkyColor(bool enabled, const float horizonColor[3], const float zenithColor[3]) {}

	///seed the cloud layer of the ER_SWARM_SKY_SUN sky, for this render only; disabled means a clear sky
	virtual void setSkyClouds(bool enabled, int seed) {}

	///set the light distance
	virtual void setLightDistance(float dist) = 0;

	///set the light ambient coefficient
	virtual void setLightAmbientCoeff(float ambientCoeff) = 0;

	///set the light diffuse coefficient
	virtual void setLightDiffuseCoeff(float diffuseCoeff) = 0;

	///set the light specular coefficient
	virtual void setLightSpecularCoeff(float specularCoeff) = 0;

	///share of the direct light a shadowed surface keeps on the ray-cast path: 0.8 is the rasteriser's floor, 0 a full shadow
	virtual void setShadowLightCoeff(float shadowLightCoeff) {}

	///ER_SWARM_THERMAL: the air in degrees Celsius, which is the sky at the horizon and what a passive surface starts from
	virtual void setAirTemperature(float celsius) {}

	///ER_SWARM_THERMAL: apparent temperature of the clear sky straight up, in degrees Celsius
	virtual void setSkyTemperature(float celsius) {}

	///ER_SWARM_THERMAL: seed of the frame's sensor grain
	virtual void setThermalSeed(int seed) {}

	///ER_SWARM_LOW_LIGHT: photo-electrons a pixel collects in one exposure for linear light 1.0
	virtual void setSensorPhotons(float photons) {}

	///ER_SWARM_LOW_LIGHT: read noise of one pixel, in electrons
	virtual void setSensorReadNoise(float electrons) {}

	///ER_SWARM_LOW_LIGHT: the largest gain the auto exposure may put on linear light
	virtual void setSensorGainCap(float gainCap) {}

	///ER_SWARM_LOW_LIGHT: seed of the frame's grain
	virtual void setSensorSeed(int seed) {}

	///a spot light for this render only: position, unit direction, full cone angle in degrees, range and intensity at 1 m
	virtual void setSpotLight(bool enabled, const float spot[9]) {}

	///ER_SWARM_DAYLIGHT: scale on the linear light before the film curve; 1 is the sky as built
	virtual void setExposure(float exposure) {}

	///ER_SWARM_DAYLIGHT: metres at which a hit is 63 % haze; 0 turns the haze off
	virtual void setHazeDistance(float hazeDistance) {}

	///ER_SWARM_DAYLIGHT: a loaded equirectangular texture as the sky, turned by yaw degrees about the up axis, for this render only
	virtual void setSkyPhoto(bool enabled, int textureUniqueId, float yawDegrees) {}

	///ER_SWARM_DAYLIGHT: half side of the fine shadow grid about the world origin; 0 keeps one grid
	virtual void setShadowCoreRadius(float radius) {}

	///enable or disable rendering of shadows
	virtual void setShadow(bool hasShadow) = 0;

	///some undocumented flags for experimentation (todo: document)
	virtual void setFlags(int flags) = 0;

	///provide the image pixels as a part of a stream.
	virtual void copyCameraImageData(unsigned char* pixelsRGBA, int rgbaBufferSizeInPixels, float* depthBuffer, int depthBufferSizeInPixels, int* segmentationMaskBuffer, int segmentationMaskSizeInPixels, int startPixelIndex, int* widthPtr, int* heightPtr, int* numPixelsCopied) = 0;

	///render an image, using some arbitraty view and projection matrix
	virtual void render() = 0;

	///render an image using the provided view and projection matrix
	virtual void render(const float viewMat[16], const float projMat[16]) = 0;

	///render several depth-only cameras of the same scene at once; returns false
	///when unsupported so the caller falls back to per-camera render() calls.
	virtual bool renderDepthBatch(const float* viewMatrices, int numCameras, const float projMat[16], bool forceRender)
	{
		(void)viewMatrices;
		(void)numCameras;
		(void)projMat;
		(void)forceRender;
		return false;
	}

	///select which batch camera subsequent copyCameraImageData calls read from
	virtual void setBatchReadCamera(int camIndex) { (void)camIndex; }

	///load a texture from file, in png or other popular/supported format
	//virtual int loadTextureFile(const char* filename) = 0;
	virtual int loadTextureFile(const char* filename, struct CommonFileIOInterface* fileIO)=0;
	
	///register a texture using an in-memory pixel buffer of a given width and height
	virtual int registerTexture(unsigned char* texels, int width, int height) = 0;

	virtual void setProjectiveTextureMatrices(const float viewMatrix[16], const float projectionMatrix[16]) {}
	virtual void setProjectiveTexture(bool useProjectiveTexture) {}


	virtual bool getCameraInfo(int* width, int* height, float viewMatrix[16], float projectionMatrix[16], float camUp[3], float camForward[3], float hor[3], float vert[3], float* yaw, float* pitch, float* camDist, float cameraTarget[3]) const
	{
		return false;
	}

};

#endif  //LINK_VISUAL_SHAPES_CONVERTER_H
