'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const html = fs.readFileSync(path.resolve(__dirname, '../assets/webcam/index.html'), 'utf8');
const script = html.match(/<script>([\s\S]*?)<\/script>/)?.[1];
assert.ok(script, 'production webcam script exists');
const keyHelpersStart = script.indexOf('function createPageMeasurementKeys');
const keyHelpersEnd = script.indexOf('\nlet pageMeasurementKeys', keyHelpersStart);
const start = script.indexOf('function findLocalFallAlert');
const end = script.indexOf('function resetVideoReview', start);
assert.ok(start >= 0 && end > start, 'production alert and historical review functions exist');
assert.ok(keyHelpersStart >= 0 && keyHelpersEnd > keyHelpersStart, 'production page measurement key helpers exist');
const production = script.slice(keyHelpersStart,keyHelpersEnd)+script.slice(start, end);

function harness() {
  const nodes = new Map();
  const review = {time: null};
  let source = 10, browser = 1700000000000;
  const create = () => ({textContent: '', hidden: false, disabled: false});
  const context = vm.createContext({
    diagnosticState: {local_fall_alerts: [], page_measurements: {fall_alert_transitions: []}},
    pageMeasurementKeys: {alertDisplay: new Set()},
    localFallAlertCurrentId: null,
    videoReview: review,
    active: true,
    $: id => { if (!nodes.has(id)) nodes.set(id, create()); return nodes.get(id); },
    afterPagePaint: cb => cb(),
    pageDisplayClock: () => ({video_source_time_s: source, video_time_read_from: review.time === null ? 'video.currentTime' : 'videoReview.time',
      browser_time_unix_ms: browser++, browser_time_iso: '2026-01-01T00:00:00.000Z', mode: review.time === null ? 'realtime' : 'review'}),
    fmtTime: t => `t${Number(t).toFixed(1)}`,
    renderTemporal() {},
  });
  vm.runInContext(production, context);
  return {context, nodes, run: code => vm.runInContext(code, context), setSource: value => { source = value; }};
}

function confirmed(eventId, t, targetEpoch = 'rgb-4') {
  return {state: 'confirmed', current_target_confirmed: true, current_event_id: eventId,
    event_id: eventId, last_confirmed_event_id: eventId, target_epoch: targetEpoch,
    event_target_epoch: targetEpoch, confirmed_at_s: t - 0.2, lifecycle: 'ongoing_confirmed'};
}

function pending(eventId, t, targetEpoch = 'rgb-4') {
  return {state: 'unobservable', current_target_confirmed: false, current_event_id: null,
    event_id: eventId, last_confirmed_event_id: eventId, target_epoch: targetEpoch,
    event_target_epoch: targetEpoch, reason_code: 'recovery_pending', lifecycle: 'recovering'};
}

function stateAt(h, t) {
  h.context.videoReview.time = t;
  const snapshot = h.run(`alarmSnapshotForTime(${t})`);
  return snapshot && {
    event_id: snapshot.event_id,
    recovery_status: snapshot.historical_recovery_status,
    recovery_scope: snapshot.historical_recovery_scope,
    acknowledged: snapshot.historical_acknowledged,
    recovered: snapshot.historical_recovered,
  };
}

test('recovery_pending keeps the acknowledged alert; same event reconfirms once; explicit recovery closes it', () => {
  const h = harness();
  const eventId = 'rgb-fall-0003';
  h.setSource(35.6);
  h.run(`observeLocalFallAlert(${JSON.stringify(confirmed(eventId, 35.6))}, 35.6)`);
  h.setSource(35.7);
  h.run(`renderLocalFallAlert({...findLocalFallAlert(${JSON.stringify(eventId)}), active:true}, 'realtime')`);

  h.setSource(37.7);
  h.run(`observeLocalFallAlert(${JSON.stringify(pending(eventId, 37.7))}, 37.7, {fall_evidence_status:'recovery_pending'})`);
  let event = h.context.diagnosticState.local_fall_alerts[0];
  assert.equal(event.recovered, false, 'pending recovery is not closure');
  assert.equal(event.recovery_status, 'recovering');
  h.run(`renderLocalFallAlert({...findLocalFallAlert(${JSON.stringify(eventId)}), active:true}, 'realtime')`);
  assert.match(h.nodes.get('fall-local-alert-state').textContent, /正在观察恢复/);

  h.context.active = false;
  h.run(`renderLocalFallAlert({...findLocalFallAlert(${JSON.stringify(eventId)}), active:true}, 'realtime')`);
  assert.equal(h.nodes.get('fall-local-alert-ack').disabled, false, 'an unresolved alert stays acknowledgeable after local analysis completes');
  h.run('acknowledgeLocalFallAlert()');
  h.run('acknowledgeLocalFallAlert()');
  assert.equal(event.acknowledged, true);
  assert.equal(h.context.diagnosticState.page_measurements.fall_alert_transitions.filter(x => x.kind === 'acknowledged').length, 1);
  assert.match(h.nodes.get('fall-local-alert-state').textContent, /正在观察恢复 · 已知晓/);

  h.setSource(37.8);
  h.run(`observeLocalFallAlert(${JSON.stringify(confirmed(eventId, 37.8))}, 37.8)`);
  event = h.context.diagnosticState.local_fall_alerts[0];
  assert.equal(h.context.diagnosticState.local_fall_alerts.length, 1, 'reconfirmation reuses the same event');
  assert.equal(h.context.diagnosticState.page_measurements.fall_alert_transitions.filter(x => x.kind === 'alarm_created').length, 1);
  assert.equal(event.acknowledged, true, 'acknowledgement survives same-event reconfirmation');
  assert.equal(event.recovered, false);
  assert.equal(event.recovery_status, 'not_established');

  h.setSource(38.5);
  const lowSupport = {...pending(eventId, 38.5, 'rgb-5'), target_epoch:'rgb-5', event_target_epoch:'rgb-4',
    reason_code:'low_support_ready', lifecycle:'low_posture_ready',
    transitions:[{kind:'rearmed', t_s:38.5, previous_event_id:eventId, recovery_scope:'low_posture_only'}]};
  h.run(`observeLocalFallAlert(${JSON.stringify(lowSupport)}, 38.5)`);
  assert.equal(event.recovered, false, 'low posture support is not recovery confirmation');
  assert.equal(event.recovery_status, 'low_support_only');

  h.setSource(39.0);
  const explicitRecovery = {...lowSupport, state:'normal', reason_code:'no_supported_fall', lifecycle:'observing',
    target_epoch:'rgb-5', event_target_epoch:'rgb-4',
    transitions:[{kind:'rearmed', t_s:39.0, previous_event_id:eventId, recovery_scope:'standing_or_seated'}]};
  h.run(`observeLocalFallAlert(${JSON.stringify(explicitRecovery)}, 39.0)`);
  assert.equal(event.recovered, true, 'only associated standing/seated recovery closes the alarm');
  assert.equal(event.recovery_status, 'confirmed');

  h.setSource(42.0);
  h.run(`observeLocalFallAlert(${JSON.stringify(confirmed('rgb-fall-0004', 42.0, 'rgb-5'))}, 42.0)`);
  assert.equal(h.context.diagnosticState.local_fall_alerts.length, 2, 'independent event creates a new alarm');
  assert.equal(h.context.diagnosticState.page_measurements.fall_alert_transitions.filter(x => x.kind === 'alarm_created').length, 2);
  assert.equal(h.context.localFallAlertCurrentId, 'rgb-fall-0004');
});

test('review reconstructs pending, acknowledged, reconfirmed, partial support and recovered states by source time', () => {
  const h = harness();
  const eventId = 'rgb-fall-0003';
  h.setSource(35.6);
  h.run(`observeLocalFallAlert(${JSON.stringify(confirmed(eventId, 35.6))}, 35.6)`);
  h.setSource(35.7);
  h.run(`renderLocalFallAlert({...findLocalFallAlert(${JSON.stringify(eventId)}), active:true}, 'realtime')`);
  h.setSource(37.7);
  h.run(`observeLocalFallAlert(${JSON.stringify(pending(eventId, 37.7))}, 37.7, {fall_evidence_status:'recovery_pending'})`);
  h.run('acknowledgeLocalFallAlert()');
  h.setSource(37.8);
  h.run(`observeLocalFallAlert(${JSON.stringify(confirmed(eventId, 37.8))}, 37.8)`);
  h.setSource(38.5);
  const lowSupport = {...pending(eventId, 38.5, 'rgb-5'), target_epoch:'rgb-5', event_target_epoch:'rgb-4',
    reason_code:'low_support_ready', lifecycle:'low_posture_ready',
    transitions:[{kind:'rearmed', t_s:38.5, previous_event_id:eventId, recovery_scope:'low_posture_only'}]};
  h.run(`observeLocalFallAlert(${JSON.stringify(lowSupport)}, 38.5)`);
  h.setSource(39.0);
  h.run(`observeLocalFallAlert(${JSON.stringify({...lowSupport, transitions:[{kind:'rearmed', t_s:39.0, previous_event_id:eventId, recovery_scope:'standing_or_seated'}]})}, 39.0)`);

  assert.equal(stateAt(h, 35.6), null, 'before the real-time alarm DOM write no historical alert is shown');
  assert.deepEqual(stateAt(h, 37.7), {event_id:eventId,recovery_status:'recovering',recovery_scope:null,acknowledged:true,recovered:false});
  assert.deepEqual(stateAt(h, 37.8), {event_id:eventId,recovery_status:'not_established',recovery_scope:null,acknowledged:true,recovered:false});
  assert.deepEqual(stateAt(h, 38.5), {event_id:eventId,recovery_status:'low_support_only',recovery_scope:'low_posture_only',acknowledged:true,recovered:false});
  assert.deepEqual(stateAt(h, 39.0), {event_id:eventId,recovery_status:'confirmed',recovery_scope:'standing_or_seated',acknowledged:true,recovered:true});

  h.context.videoReview.time = 38.5;
  h.run(`renderLocalFallAlert(alarmSnapshotForTime(38.5), 'review')`);
  assert.match(h.nodes.get('fall-local-alert-state').textContent, /历史状态 · 低位支撑已见，恢复未确认 · 已知晓/);
  assert.equal(h.nodes.get('fall-local-alert-ack').hidden, true, 'review never exposes acknowledgement controls');
  assert.equal(h.nodes.get('fall-local-alert-ack').disabled, true);
  assert.equal(h.context.diagnosticState.local_fall_alerts.length, 1, 'review does not create alarms');
});

test('unrelated target changes and unassociated recovery evidence cannot close an alarm', () => {
  const h = harness();
  h.setSource(10);
  h.run(`observeLocalFallAlert(${JSON.stringify(confirmed('fall-1', 10, 'target-1'))}, 10)`);
  h.setSource(11);
  const otherTarget = {...pending('fall-1', 11, 'target-2'), target_epoch:'target-2', event_target_epoch:'target-2'};
  h.run(`observeLocalFallAlert(${JSON.stringify(otherTarget)}, 11, {fall_evidence_status:'recovery_pending'})`);
  assert.equal(h.context.diagnosticState.local_fall_alerts[0].recovered, false);
  h.setSource(12);
  const otherEventRecovery = {state:'normal', current_target_confirmed:false, target_epoch:'target-2',
    event_target_epoch:'target-2', transitions:[{kind:'rearmed', t_s:12, previous_event_id:'fall-other', recovery_scope:'standing_or_seated'}]};
  h.run(`observeLocalFallAlert(${JSON.stringify(otherEventRecovery)}, 12)`);
  assert.equal(h.context.diagnosticState.local_fall_alerts[0].recovered, false);
  assert.equal(h.context.diagnosticState.page_measurements.fall_alert_transitions.filter(x => x.kind === 'recovered').length, 0);
});

test('alert DOM recorder repairs a partially reset measurement key registry', () => {
  const h = harness();
  h.run(`pageMeasurementKeys={history:new Set(),main:new Set(),poll:new Set(),mainState:new Map()};
    recordFallAlertDomWrite({event_id:'fall-robustness',recovery_status:'not_established'},'realtime')`);
  assert.equal(typeof h.context.pageMeasurementKeys.alertDisplay?.has,'function');
  assert.equal(h.context.diagnosticState.page_measurements.fall_alert_transitions.length,1);
  assert.equal(h.context.diagnosticState.page_measurements.fall_alert_transitions[0].event_id,'fall-robustness');
});

test('starting Agent polling retains initialized reminder and fall-alert dedupe sets', () => {
  const factoryStart = script.indexOf('function createPageMeasurementKeys');
  const factoryEnd = script.indexOf('\nlet pageMeasurementKeys', factoryStart);
  const beginStart = script.indexOf('function beginAgentPolling');
  const beginEnd = script.indexOf('\nasync function submitAgentFeedback', beginStart);
  assert.ok(factoryStart >= 0 && factoryEnd > factoryStart && beginEnd > beginStart);
  const alertDisplay = new Set(['existing-alert']);
  const nodes = new Map();
  const context = vm.createContext({
    pageMeasurementKeys: {history:new Set(),main:new Set(),poll:new Set(),mainState:new Map(),
      reminderTrigger:new Set(['reminder']),reminderDisplay:new Set(['reminder-write']),alertDisplay},
    stopAgentPolling() {}, renderAgentHistory() {}, clearAgentDisplay() {}, pollAgentRun() {},
    setInterval: () => 1, serverStatus: {agent:true}, agentPollGeneration: 3,
    $: id => { if(!nodes.has(id))nodes.set(id,{dataset:{},textContent:''}); return nodes.get(id); },
  });
  vm.runInContext(script.slice(factoryStart,factoryEnd)+script.slice(beginStart,beginEnd),context);
  context.beginAgentPolling({run_id:'run-1',provider_status:{provider:'mock'}});
  assert.equal(context.pageMeasurementKeys.alertDisplay,alertDisplay);
  assert.equal(context.pageMeasurementKeys.alertDisplay.has('existing-alert'),true);
  assert.ok(context.pageMeasurementKeys.reminderTrigger instanceof Set);
  assert.ok(context.pageMeasurementKeys.reminderDisplay instanceof Set);
});

test('video frame probe safely returns empty without a browser location', () => {
  const start = script.indexOf('function videoFrameProbeRange');
  const end = script.indexOf('\nfunction shouldProbeVideoFrame',start);
  const context = vm.createContext({URLSearchParams});
  vm.runInContext(script.slice(start,end),context);
  assert.equal(context.videoFrameProbeRange(),null);
});
