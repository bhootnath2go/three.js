import { FloatType, RGBAFormat, NearestFilter, DetachedBindMode, Scene, PerspectiveCamera, Mesh, SkinnedMesh, Bone, Skeleton, PlaneGeometry, Float32BufferAttribute, Uint16BufferAttribute, Matrix4, RenderTarget, MeshBasicNodeMaterial } from 'three/webgpu';
import { mrt, velocity, vec4 } from 'three/tsl';
import { getSharedRenderer } from '../tsl/gpu-test-utils.js';

const SIZE = 8;
const STEP = 0.5; // world units the object moves sideways per frame

function createGeometry( skinned ) {

	const geometry = new PlaneGeometry( 8, 8 );

	if ( skinned ) {

		const count = geometry.getAttribute( 'position' ).count;
		const indices = new Uint16Array( count * 4 );
		const weights = new Float32Array( count * 4 );

		for ( let i = 0; i < count; i ++ ) weights[ i * 4 ] = 1;

		geometry.setAttribute( 'skinIndex', new Uint16BufferAttribute( indices, 4 ) );
		geometry.setAttribute( 'skinWeight', new Float32BufferAttribute( weights, 4 ) );

	}

	return geometry;

}

function createMaterial() {

	const material = new MeshBasicNodeMaterial();
	material.colorNode = vec4( 1, 1, 1, 1 );
	return material;

}

// `kind`: 'plain' | 'attached' | 'detached'; `boneFollowsMesh` moves the bone with the mesh (child bone).
function createObject( kind, boneFollowsMesh = true ) {

	if ( kind === 'plain' ) return new Mesh( createGeometry( false ), createMaterial() );

	const mesh = new SkinnedMesh( createGeometry( true ), createMaterial() );
	const bone = new Bone();
	const skeleton = new Skeleton( [ bone ] );

	if ( boneFollowsMesh ) {

		mesh.add( bone );
		mesh.bind( skeleton, new Matrix4() );

	} else {

		mesh.parent = null;
		mesh.bind( skeleton, new Matrix4() );
		mesh.userData.bone = bone; // bone is kept out of the mesh so it stays still

	}

	if ( kind === 'detached' ) mesh.bindMode = DetachedBindMode;

	return mesh;

}

/**
 * Renders the object for `frames + 1` frames and returns the velocity (red channel, NDC units) of the
 * center pixel of each render. The first render is the first frame the object is ever seen in, then the
 * object moves by STEP per frame. A frame boundary is what the renderer's animation loop does before each
 * frame (`nodeFrame.update()`). The loop keeps ticking on its own while the test awaits, so its ticks are
 * suppressed here and each frame is advanced explicitly, which makes the frame count deterministic. The second
 * pass of a frame (`samePass`, e.g. a shadow pass followed by the main pass) does not advance the frame.
 */
async function measure( renderer, kind, options = {} ) {

	const { frames = 2, moveObject = true, samePass = false, boneFollowsMesh = true, moveBone = false } = options;

	const scene = new Scene();
	const camera = new PerspectiveCamera( 50, 1, 0.1, 100 );
	camera.position.z = 10;
	camera.updateMatrixWorld();

	const object = createObject( kind, boneFollowsMesh );
	scene.add( object );

	if ( object.userData.bone ) scene.add( object.userData.bone );

	const renderTarget = new RenderTarget( SIZE, SIZE, { count: 2, type: FloatType, format: RGBAFormat, minFilter: NearestFilter, magFilter: NearestFilter, depthBuffer: true } );
	renderTarget.textures[ 0 ].name = 'output';
	renderTarget.textures[ 1 ].name = 'velocity';

	const results = [];

	renderer.setRenderTarget( renderTarget );
	renderer.setMRT( mrt( { output: vec4( 1, 1, 1, 1 ), velocity } ) );

	const nodeFrame = renderer._nodes.nodeFrame;
	const advanceFrame = nodeFrame.update;

	nodeFrame.update = () => {};

	const renderAndRead = async () => {

		await renderer.renderAsync( scene, camera );

		const pixels = await renderer.readRenderTargetPixelsAsync( renderTarget, SIZE / 2, SIZE / 2, 1, 1, 1 );

		return pixels[ 0 ];

	};

	for ( let frame = 0; frame <= frames; frame ++ ) {

		if ( frame > 0 ) {

			if ( moveObject ) object.position.x += STEP;
			if ( moveBone && object.skeleton ) object.skeleton.bones[ 0 ].position.x += STEP;

		}

		scene.updateMatrixWorld( true );

		advanceFrame.call( nodeFrame );

		results.push( await renderAndRead() );

		if ( samePass ) results.push( await renderAndRead() );

	}

	nodeFrame.update = advanceFrame;

	renderer.setMRT( null );
	renderer.setRenderTarget( null );
	renderTarget.dispose();

	return results;

}

async function withBackend( backend, assert, run ) {

	const renderer = await getSharedRenderer( backend );

	if ( renderer === null ) {

		assert.ok( true, `SKIPPED: "${ backend }" backend is not available in this environment.` );
		return;

	}

	await run( renderer );

}

export default QUnit.module( 'Nodes', () => {

	QUnit.module( 'Accessors', () => {

		QUnit.module( 'VelocityNode', () => {

			for ( const backend of [ 'webgpu', 'webgl' ] ) {

				QUnit.test( `TD-2 plain mesh velocity: zero on the first frame and constant while moving [${ backend }]`, async ( assert ) => {

					await withBackend( backend, assert, async ( renderer ) => {

						const v = await measure( renderer, 'plain' );

						assert.strictEqual( v[ 0 ], 0, 'First frame: the mesh was just added, so velocity is zero.' );
						assert.ok( Math.abs( v[ 1 ] ) > 1e-3, 'A moving mesh reports a non-zero velocity.' );
						assert.ok( Math.abs( v[ 2 ] - v[ 1 ] ) < 1e-5, 'Constant movement gives constant velocity.' );

					} );

				} );

				QUnit.test( `TD-2 a plain mesh that does not move has zero velocity [${ backend }]`, async ( assert ) => {

					await withBackend( backend, assert, async ( renderer ) => {

						const v = await measure( renderer, 'plain', { moveObject: false } );

						assert.deepEqual( v, [ 0, 0, 0 ], 'Velocity stays zero.' );

					} );

				} );

				QUnit.test( `TD-2 a plain mesh gives the same velocity when rendered twice in a frame [${ backend }]`, async ( assert ) => {

					await withBackend( backend, assert, async ( renderer ) => {

						const v = await measure( renderer, 'plain', { frames: 2, samePass: true } );

						assert.strictEqual( v[ 0 ], 0, 'First frame, first pass: zero.' );
						assert.strictEqual( v[ 1 ], 0, 'First frame, second pass: zero.' );
						assert.ok( Math.abs( v[ 3 ] - v[ 2 ] ) < 1e-6, 'Both passes of the moving frame report the same velocity.' );

					} );

				} );

				QUnit.test( `TD-1 attached skinned mesh reports the same velocity as a plain mesh moving the same way [${ backend }]`, async ( assert ) => {

					await withBackend( backend, assert, async ( renderer ) => {

						const plain = await measure( renderer, 'plain' );
						const skinned = await measure( renderer, 'attached' );

						assert.strictEqual( skinned[ 0 ], 0, 'First frame velocity is zero.' );
						assert.ok( Math.abs( plain[ 1 ] ) > 1e-3, 'Control: plain mesh moves.' );
						assert.ok( Math.abs( skinned[ 1 ] / plain[ 1 ] - 1 ) < 0.01, `Ratio is 1.00 (got ${ ( skinned[ 1 ] / plain[ 1 ] ).toFixed( 3 ) }).` );
						assert.ok( Math.abs( skinned[ 2 ] / plain[ 2 ] - 1 ) < 0.01, `Ratio stays 1.00 on the next frame (got ${ ( skinned[ 2 ] / plain[ 2 ] ).toFixed( 3 ) }).` );

					} );

				} );

				QUnit.test( `TD-3 detached skinned mesh velocity is unchanged: mesh movement and bone movement each define it [${ backend }]`, async ( assert ) => {

					await withBackend( backend, assert, async ( renderer ) => {

						const plain = await measure( renderer, 'plain' );
						const detachedMeshOnly = await measure( renderer, 'detached', { boneFollowsMesh: false } );
						const detachedBoneOnly = await measure( renderer, 'detached', { moveObject: false, moveBone: true } );

						assert.ok( Math.abs( plain[ 1 ] ) > 1e-3, 'Control: plain mesh moves.' );
						assert.ok( Math.abs( detachedMeshOnly[ 1 ] / plain[ 1 ] - 1 ) < 0.01, `Detached mesh moving while its bone stays still matches a plain mesh (got ${ ( detachedMeshOnly[ 1 ] / plain[ 1 ] ).toFixed( 3 ) }).` );
						assert.ok( Math.abs( detachedBoneOnly[ 1 ] / plain[ 1 ] - 1 ) < 0.01, `Detached mesh whose bone moves while the mesh stays still matches a plain mesh (got ${ ( detachedBoneOnly[ 1 ] / plain[ 1 ] ).toFixed( 3 ) }).` );

					} );

				} );

			}

		} );

	} );

} );
