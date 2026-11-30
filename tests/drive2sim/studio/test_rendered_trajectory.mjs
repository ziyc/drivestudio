// Kiểm tra phát lại quỹ đạo đã render: hệ toạ độ, thời gian và thông số camera.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readRenderedTrajectory, trajectorySceneFrame } from '../../../drive2sim/studio/frontend/src/viewer/renderedTrajectory.ts';

const camera = { name: 'front', width: 800, height: 400,
  c2w: Array.from({length: 12}, () => [1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]),
  K: Array.from({length: 12}, () => [400,0,400,0,400,200,0,0,1]) };
const pose = (frame, rotation = [1,0,0,0]) => ({frame, T_camera_world: {translation: [1,2,3], rotation_wxyz: rotation}});
const document = () => ({schema_version: 'd2s-trajectory/0.1', frame: 'drivestudio_world', camera: {source_camera_id: 'front'}, fps: 24, poses: [pose(4), pose(8), pose(6)]});

test('keeps video order, nonzero first scene frame, sparse and reversed scene time', () => {
  const path = readRenderedTrajectory(document(), [camera]);
  assert.deepEqual(path.frames, [4,8,6]);
  assert.equal(path.fps, 24);
  assert.equal(trajectorySceneFrame(path, 0), 4);
  assert.equal(trajectorySceneFrame(path, 0.5), 6);
  assert.equal(trajectorySceneFrame(path, 1.5), 7);
  assert.equal(trajectorySceneFrame(path, 99), 6);
  assert.deepEqual(path.camera.c2w[0], [1,0,0,1,0,1,0,2,0,0,1,3,0,0,0,1]);
});
test('reads wxyz rotation and selects the source camera for colour', () => {
  const doc = document(); doc.poses = [pose(4, [Math.SQRT1_2, 0, 0, Math.SQRT1_2])];
  const path = readRenderedTrajectory(doc, [{...camera, name:'side'}, camera]);
  assert.equal(path.sourceCameraIndex, 1);
  assert.ok(Math.abs(path.camera.c2w[0][1] + 1) < 1e-12);
  assert.ok(Math.abs(path.camera.c2w[0][4] - 1) < 1e-12);
});
test('scales intrinsics and honours a saved horizontal field of view', () => {
  const doc = document(); doc.camera.width = 400; doc.camera.height = 200;
  assert.deepEqual(readRenderedTrajectory(doc, [camera]).camera.K[0], [200,0,200,0,200,100,0,0,1]);
  doc.camera.fov_deg = 90;
  assert.ok(Math.abs(readRenderedTrajectory(doc, [camera]).camera.K[0][0] - 200) < 1e-10);
});
test('rejects wrong coordinate systems, missing cameras, invalid poses and scene frames', () => {
  for (const change of [d => d.frame = 'world', d => d.camera.source_camera_id = 'missing', d => d.poses[0].frame = 12, d => d.poses[0].T_camera_world.rotation_wxyz = [0,0,0,0], d => d.fps = 0]) {
    const doc = document(); change(doc);
    assert.throws(() => readRenderedTrajectory(doc, [camera]));
  }
});
