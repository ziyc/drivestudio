// Kiểm tra bản TypeScript của phép chỉnh actor (viewer/actorEdit.ts) bằng ca kiểm chung với pytest
// (tests/drive2sim/fixtures/actor_edit_cases.json), cộng sửa phiên bản và so sánh hai phiên bản.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { applyActorEdit, diffEdits, hasActorChanges, editSummary, editTrack, emptyEdit, sameEdit, withKey, withoutActor, withoutKey, withState } from '../../../drive2sim/studio/frontend/src/viewer/actorEdit.ts';

const cases = JSON.parse(readFileSync(new URL('../fixtures/actor_edit_cases.json', import.meta.url), 'utf8'));
const close = (actual, expected) => {
  assert.equal(actual.length, expected.length);
  actual.forEach((pose, i) => {
    if (expected[i] === null) return assert.equal(pose, null);
    assert.ok(pose, `frame ${i} should have a pose`);
    pose.forEach((v, j) => assert.ok(Math.abs(v - expected[i][j]) <= cases.tolerance, `frame ${i}[${j}]: ${v} vs ${expected[i][j]}`));
  });
};
const T = (x = 0, y = 0) => [1, 0, 0, x, 0, 1, 0, y, 0, 0, 1, 0, 0, 0, 0, 1];

for (const c of cases.tracks) test(`shared: ${c.name}`, () => close(editTrack(c.entry, c.recorded), c.expected));
for (const c of cases.errors) test(`shared error: ${c.name}`, () => assert.throws(() => editTrack(c.entry, c.recorded), /absent/));
for (const c of cases.apply) test(`shared apply: ${c.name}`, () => {
  const { table, errors } = applyActorEdit(c.edit, c.recorded);
  assert.deepEqual(errors, {});
  assert.deepEqual(table.track_ids, c.expected.track_ids);
  table.T_object_world.forEach((row, f) => close(row, c.expected.T_object_world[f]));
});

test('apply reports invalid keys per track instead of throwing', () => {
  const edit = { ...emptyEdit('sha256:' + '0'.repeat(64), ['a', 'b']), actors: { a: { keys: [{ frame: 1, T: T() }] }, b: { state: 'hidden' } } };
  const { table, errors } = applyActorEdit(edit, { track_ids: ['a', 'b'], T_object_world: [[T(), T()], [null, T()]] });
  assert.match(errors.a, /absent/);
  assert.deepEqual(table.T_object_world[0][0], T());
  assert.equal(table.T_object_world[0][1], null);
});

test('editing helpers keep edit.json minimal', () => {
  let edit = emptyEdit('sha256:' + '0'.repeat(64), ['a']);
  edit = withState(edit, 'a', 'hidden');
  assert.deepEqual(edit.actors, { a: { state: 'hidden', keys: [] } });
  edit = withState(edit, 'a', 'visible');
  assert.deepEqual(edit.actors, {});
  edit = withKey(edit, 'a', 5, T(1));
  edit = withKey(edit, 'a', 2, T(2));
  edit = withKey(edit, 'a', 5, T(3));
  assert.deepEqual(edit.actors.a.keys.map((k) => [k.frame, k.T[3]]), [[2, 2], [5, 3]]);
  assert.deepEqual(withKey(edit, 'a', 7, T(4), true).actors.a.keys.map((k) => k.frame), [7]);
  edit = withoutKey(edit, 'a', 2);
  assert.deepEqual(edit.actors.a.keys.map((k) => k.frame), [5]);
  assert.deepEqual(editSummary(edit), { hidden: 0, deleted: 0, moved: 1 });
  assert.deepEqual(withoutActor(edit, 'a').actors, {});
});

test('diff lists actors whose state or keys changed', () => {
  const base = emptyEdit('sha256:' + '0'.repeat(64), ['a', 'b', 'c', 'd']);
  const a = { ...base, actors: { a: { state: 'hidden' }, b: { keys: [{ frame: 1, T: T(1) }] }, c: { state: 'deleted' } } };
  const b = { ...base, actors: { a: { state: 'deleted' }, b: { keys: [{ frame: 1, T: T(2) }] }, c: { state: 'deleted', keys: [] }, d: { state: 'hidden' } } };
  assert.deepEqual(diffEdits(a, b), [
    { track_id: 'a', state: ['hidden', 'deleted'], keys: false },
    { track_id: 'b', state: null, keys: true },
    { track_id: 'd', state: ['visible', 'hidden'], keys: false },
  ]);
  assert.ok(sameEdit(a, a) && !sameEdit(a, b));
});


test('checkpoint overlay cannot represent hidden, deleted or moved actors, including saved edits', () => {
  const original = emptyEdit('sha256:' + '0'.repeat(64), ['car']);
  assert.equal(hasActorChanges(null), false);
  assert.equal(hasActorChanges(original), false);
  for (const state of ['hidden', 'deleted']) {
    const edited = withState(original, 'car', state);
    assert.equal(hasActorChanges(edited), true);
    assert.equal(hasActorChanges(JSON.parse(JSON.stringify(edited))), true);
    assert.equal(hasActorChanges(withState(edited, 'car', 'visible')), false);
  }
  const moved = withKey(original, 'car', 0, T(4, 2));
  assert.equal(hasActorChanges(moved), true);
  assert.equal(hasActorChanges(withoutActor(moved, 'car')), false);
});
