'use strict';

// Deterministic local DOM mock for the production main-card state recorder.
// No browser, camera, network, or provider is used.
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const root = path.resolve(__dirname, '..');
const html = fs.readFileSync(path.join(root, 'assets/webcam/index.html'), 'utf8');
const script = html.match(/<script>([\s\S]*?)<\/script>/)?.[1];
if (!script) throw new Error('production webcam script not found');
const begin = script.indexOf('function recordMainCardUpdate(');
const end = script.indexOf('\nfunction enrichMainCardFromHistory', begin);
if (begin < 0 || end < 0) throw new Error('production card recorder not found');

const nodes = new Map();
const context = vm.createContext({
  diagnosticState: {page_measurements: {
    history_list_insertions: [], main_probability_card_updates: [],
    main_probability_card_state_transitions: [], projection_polls: [], poll_errors: [],
  }},
  pageMeasurementKeys: {history: new Set(), main: new Set(), poll: new Set(), mainState: new Map()},
  activeAgentRun: {run_id: 'run-local-mock', provider: 'mock'},
  agentHistoryCache: [], videoReview: {time: null}, active: true,
  video: {currentTime: 0},
  AGENT_CHOICE_OPTIONS: {
    evidence_sufficiency: {sufficient: '充分', insufficient: '不足', conflicting: '冲突'},
    next_step: {emit_result: '输出结果', observe_more: '继续观察', request_review: '请求复核'},
  },
  afterPagePaint: callback => callback(),
  pageDisplayClock: () => context.mockClock,
  $: id => {
    if (!nodes.has(id)) nodes.set(id, {textContent: '—'});
    return nodes.get(id);
  },
});
vm.runInContext(script.slice(begin, end), context);

const result = {
  status: 'ready', decision_id: 'decision-mock-window-1', task_id: 'task-mock-window-1',
  provider: 'mock', probability_kind: 'synthetic_fixture', fall_probability: 0.86,
  source_time: 2.8, source_window: {start_s: 1.2, end_s: 2.7},
  provider_metadata: {answers: {
    evidence_sufficiency: {probabilities: {sufficient: 0.9, insufficient: 0.1, conflicting: 0}},
    next_step: {probabilities: {emit_result: 0.8, observe_more: 0.2, request_review: 0}},
  }},
};

function addState({source, wallMs, scope, reasonCodes = [], applicable = scope === 'current'}) {
  context.mockClock = {
    video_source_time_s: source, video_time_read_from: 'video.currentTime',
    browser_time_unix_ms: wallMs, browser_time_iso: new Date(wallMs).toISOString(), mode: 'realtime',
  };
  const projection = {
    current_applicable: applicable,
    latest_task_status: 'completed',
    latest_result: {status: 'ready', decision_id: result.decision_id, task_id: result.task_id,
      source_time: result.source_time, reason_codes: []},
    stale_reason_codes: reasonCodes,
  };
  const displayed = scope === 'empty' ? null : result;
  context.recordMainCardUpdate(displayed, scope, {
    projection, run_id: 'run-local-mock', task_id: result.task_id,
    source_time_s: result.source_time, decision_id: result.decision_id,
    reason_codes: reasonCodes,
  });
}

// Recreates the observed same-decision transition: first available in history,
// briefly current after evidence catches up, historical again after freshness expires,
// then empty when the result is no longer shown by the live projection.
addState({source: 4.6, wallMs: 1000, scope: 'historical', reasonCodes: ['ACTION_TARGET_UNAVAILABLE'], applicable: false});
addState({source: 4.9, wallMs: 1300, scope: 'current', applicable: true});
addState({source: 5.5, wallMs: 1900, scope: 'historical', reasonCodes: ['RESULT_SOURCE_AGE_EXCEEDED'], applicable: false});
addState({source: 5.8, wallMs: 2200, scope: 'empty', reasonCodes: ['NO_READY_RESULT'], applicable: false});

const transitions = context.diagnosticState.page_measurements.main_probability_card_state_transitions;
if (transitions.map(row => row.display_state).join(',') !== 'historical,current,historical,empty') {
  throw new Error(`unexpected state transitions: ${transitions.map(row => row.display_state).join(',')}`);
}
if (transitions[0].decision_id !== transitions[1].decision_id || transitions[1].decision_id !== transitions[2].decision_id) {
  throw new Error('same-decision transition was not preserved');
}

const intervals = [];
for (let i = 0; i < transitions.length - 1; i++) {
  const a = transitions[i], b = transitions[i + 1];
  intervals.push({
    display_state: a.display_state, decision_id: a.decision_id,
    video_source_start_s: a.video_source_time_s, video_source_end_s: b.video_source_time_s,
    video_source_duration_s: +(b.video_source_time_s - a.video_source_time_s).toFixed(3),
    browser_start_unix_ms: a.browser_time_unix_ms, browser_end_unix_ms: b.browser_time_unix_ms,
    wall_duration_s: +((b.browser_time_unix_ms - a.browser_time_unix_ms) / 1000).toFixed(3),
  });
}
const output = {
  schema: 'fallpre.main_card_state_timeline.mock.v1',
  source: 'production recordMainCardUpdate() with deterministic DOM/clock mock',
  provider: 'mock synthetic fixture only', camera: false, network: false,
  timeline: transitions,
  intervals,
  summary: {
    first_write_rows: context.diagnosticState.page_measurements.main_probability_card_updates.length,
    state_transitions: transitions.length,
    same_decision_transitions: transitions.filter(row => row.decision_id === result.decision_id).length,
    current_video_source_s: intervals.filter(row => row.display_state === 'current').reduce((n, row) => n + row.video_source_duration_s, 0),
    current_wall_s: intervals.filter(row => row.display_state === 'current').reduce((n, row) => n + row.wall_duration_s, 0),
  },
};
const outArg = process.argv.find(arg => arg.startsWith('--out='));
if (outArg) {
  const out = path.resolve(root, outArg.slice('--out='.length));
  fs.mkdirSync(path.dirname(out), {recursive: true});
  fs.writeFileSync(out, JSON.stringify(output, null, 2) + '\n');
} else {
  process.stdout.write(JSON.stringify(output, null, 2) + '\n');
}
