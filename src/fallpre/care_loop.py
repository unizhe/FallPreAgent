"""Single Agent bridge. Source decisions are authoritative; execution is dry-run only."""
from __future__ import annotations

import hashlib
import json
import math
from copy import deepcopy
from datetime import datetime, timezone

from .event_interface import EventInterface
from .event_store import AUTHORITY, POSE_AUTHORITY, EventStore
from .execution import ExecutionService
from .schemas import RiskDecision, Snapshot
from .state_store import StateStore


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


# Dwell in video seconds so a faster camera does not end the movement sooner.
RISE_END_HOLD_S = 0.30
CHECK_HOLD_S = 0.60  # Demonstration policy; measured after a reminder, in source seconds.


def current_body_cue(payload):
    """Only use the intent tool's named, current observation for this policy."""
    sample = payload.get('body_risk') or {}
    t = payload['source_time_s']
    if (sample.get('name') != 'rapid_hip_descent_with_increasing_torso_tilt'
            or sample.get('observed_at') != t):
        return None
    if sample.get('status') == 'not_established':
        return 'not_established'
    span = sample.get('support_window_s')
    if (sample.get('status') == 'candidate' and isinstance(span, (list, tuple)) and len(span) == 2
            and type(span[0]) in (int, float) and t - 2 <= span[0] < t and span[1] == t):
        return 'candidate'
    return None


def _settled_rise_posture(pending, label, t):
    if label not in ('standing', 'seated'):
        pending.pop('terminal_label', None)
        pending.pop('terminal_since_s', None)
        return None
    if pending.get('terminal_label') != label:
        pending.update(terminal_label=label, terminal_since_s=t)
    if t + 1e-9 >= pending['terminal_since_s'] + RISE_END_HOLD_S:
        return 'observed_standing' if label == 'standing' else 'returned_to_seated'
    return None


def perception_payload(stream, row):
    """Adapt recorded live-engine output without rerunning any alarm policy."""
    f = row['primary']
    key = f'{stream}/{f["event_id"]}' if f.get('event_id') else None
    rearmed = next((x for x in f.get('transitions', []) if x.get('kind') == 'rearmed'
                    and x.get('recovery_scope') == 'standing_or_seated'), None)
    visible = (row.get('camera_stable') is True and row.get('pose_count') == 1
               and row.get('target_epoch') is not None and row.get('temporal_status') == 'ready')
    return dict(schema_version=1, stream_id=stream, source_time_s=row['source_time_s'],
                identity=dict(action_epoch=row.get('target_epoch')),
                observation=dict(observable=visible, event_decidable=f['state'] != 'unobservable'),
                current_action=dict(label=row['action']),
                fall_process=dict(head=deepcopy(row.get('head')), changes_alarm=False),
                event=dict(state=f['state'], event_key=key, lifecycle=f.get('lifecycle'),
                           active_event_key=key if f.get('current_event_id') else None,
                           transitions=deepcopy(f.get('transitions', [])),
                           recovery_confirmed=True if rearmed else None,
                           recovery_status='confirmed' if rearmed else 'not_established',
                           alarm_authority=AUTHORITY),
                notification=dict(emit=bool(f.get('new_event')), external_action_performed=False))


def live_perception_payload(stream, result):
    """Project the live engine's primary result onto the Agent's schema v1."""
    payload = perception_payload(stream, dict(
        primary=result['fall'], source_time_s=result['source_time'],
        action=result['action']['label'],
        target_epoch=result['action'].get('selection', {}).get('target_epoch'),
        camera_stable=result['quality'].get('camera_stable'),
        pose_count=len(result['persons']),
        temporal_status=result.get('temporal', {}).get('status'),
        head=result.get('tail_process_shadow', {}).get('head'),
    ))
    if result.get('fall_mode') == 'pose':
        f = result['fall']
        active = f.get('current_event_id') if f.get('current_target_confirmed') else None
        linked = f.get('event_id') if payload['event']['recovery_confirmed'] else active
        payload['event'].update(alarm_authority=POSE_AUTHORITY, event_key=f'{stream}/{linked}' if linked else None)
    if 'body_risk' in result:
        payload['body_risk'] = result['body_risk']
        # A fresh geometric observation does not require a completed ST window.
        if result['body_risk'].get('status') in ('candidate', 'not_established'):
            payload['observation']['observable'] = (result['quality'].get('camera_stable') is True
                and len(result['persons']) == 1 and result['action'].get('target_index') == 0
                and payload['identity']['action_epoch'] is not None)
    if 'bedside_step' in result:
        payload['bedside_step'] = result['bedside_step']
    return payload


class CareLoop:
    """One owner processes observations and applies replies, in source-time order.

    Reminder scenario: one simulated stand-steady cue following observed seated →
    standing_up, with a 30 source-second cooldown. This is an activity cue,
    not a validated instability detector or pre-fall prediction.
    """
    def __init__(self, events: EventStore, execution_store: StateStore, *, model_reminders=False):
        self.events = events
        self.api = EventInterface(events)
        self.actions = execution_store
        self.tools = self
        self.model_reminders = model_reminders
        self.executor = ExecutionService(execution_store, self._validate, dry_run=True)
        events.db.executescript('''
            CREATE TABLE IF NOT EXISTS care_feedback(key TEXT PRIMARY KEY, body TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS care_progress(key TEXT PRIMARY KEY, body TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS care_suggestions(key TEXT PRIMARY KEY, body TEXT NOT NULL);
        ''')

    def list_tools(self):
        return [dict(name=name) for name in ("get_event", "get_evidence", "list_events", "processing_history")]

    def call(self, name, arguments):
        if name not in {x["name"] for x in self.list_tools()}:
            raise ValueError("Unsupported tool")
        return getattr(self.api, name)(**arguments)

    def _validate(self, decision, action):
        if action == 'FALL_ALARM':
            if not self.events.get_event(decision.binding_id)['confirmed']:
                raise ValueError('No authoritative confirmed event')
        elif action not in ('STAND_STEADY_REMINDER', 'REQUEST_CHECK') or decision.rule_version != 'care-simulation-v1':
            raise ValueError('Unsupported simulated action')

    def _execute(self, key, stream, t, action):
        # StateStore's unique cache key survives a restart between persistence
        # and dispatch. Reuse its execution journal and action idempotency.
        cache_key = json.dumps([key, action]) if action == 'REQUEST_CHECK' else key
        decision = self.actions.cached_decision(cache_key)
        if decision is None:
            snap = Snapshot(t_s=t, person_id=stream, binding_id=key)
            if action == 'REQUEST_CHECK':
                prior = self.actions.cached_decision(key)
                if prior is None or prior.outcome != 'STAND_STEADY_REMINDER':
                    raise ValueError('A check requires the original reminder event')
                event = self.actions.get_event(prior.event_id)
            else:
                event = self.actions.create_event(snap, 'alarm' if action == 'FALL_ALARM' else 'reminder', t)
            revision = event.revision + 1
            decision = RiskDecision(event_id=event.event_id, event_revision=revision,
                                    snapshot_id=snap.snapshot_id, person_id=stream, binding_id=key,
                                    branch=event.branch, outcome=action, allowed_actions=[action],
                                    issued_at_s=t, expires_at_s=t+1, action_sequence=revision,
                                    confirmed_alarm=action == 'FALL_ALARM', rule_version='care-simulation-v1')
            event.revision = revision
            event.outcome = action
            event.latest_decision_id = decision.decision_id
            event.confirmed_alarm = decision.confirmed_alarm
            self.actions.commit_decision(event, revision-1, decision, cache_key)
        return self.executor.execute(decision.decision_id, action).model_dump()

    def acknowledge_check(self, event_key):
        """Record the demo caregiver's click on the specific simulated check."""
        with self.events.db:
            self.events.db.execute('BEGIN IMMEDIATE')
            row = self.events.db.execute('SELECT body FROM care_feedback WHERE key=?', (event_key,)).fetchone()
            feedback = json.loads(row[0]) if row else {}
            check = feedback.get('check_receipt')
            if not check or check['status'] != 'SIMULATED':
                raise ValueError('No simulated check awaiting a caregiver')
            if 'handoff' not in feedback:
                feedback['handoff'] = dict(status='accepted', simulated=True, event_id=check['event_id'],
                                           action_id=check['action_id'], actor='demo-caregiver',
                                           accepted_at=datetime.now(timezone.utc).isoformat())
                self.events.db.execute('UPDATE care_feedback SET body=? WHERE key=?', (json.dumps(feedback), event_key))
            return feedback['handoff']

    def webcam_history(self, session, stream):
        """Recent simulated interventions in this run; human acceptance is a separate receipt."""
        episodes = []
        for row in self.actions.conn.execute(
            "SELECT id,binding FROM events WHERE person=? AND branch IN ('reminder','alarm') ORDER BY rowid DESC LIMIT 12",
            (stream,),
        ):
            key = row['binding']
            if json.loads(key)[:2] != [session, stream]:
                continue
            actions = []
            for item in self.actions.conn.execute(
                "SELECT a.body,d.body AS decision FROM actions a JOIN decisions d ON a.decision_id=d.id "
                "WHERE a.event_id=? ORDER BY a.rowid", (row['id'],),
            ):
                receipt = json.loads(item['body'])
                actions.append(dict(action=receipt['action_type'], status=receipt['status'],
                                    source_time_s=json.loads(item['decision'])['issued_at_s']))
                if json.loads(key)[-2] == 'bedside-step':
                    actions[-1]['reason'] = 'bedside_step'
                if receipt['action_type'] == 'FALL_ALARM':
                    delivery = self.events.db.execute(
                        'SELECT receipt FROM perception_simulated_deliveries WHERE event_key=?', (key,)).fetchone()
                    if delivery:
                        actions[-1].update(local_receipt=json.loads(delivery[0]),
                                           source_event_id=json.loads(key)[2].removeprefix(stream + '/'))
            fb = self.events.db.execute('SELECT body FROM care_feedback WHERE key=?', (key,)).fetchone()
            feedback = json.loads(fb[0]) if fb else {}
            episodes.append(dict(event_id=row['id'], actions=actions, outcome=feedback.get('outcome'),
                                 observed_at_s=feedback.get('observed_at_s'), handoff=feedback.get('handoff')))
        return episodes

    def accept_webcam_check(self, session, stream, event_id):
        row = self.actions.conn.execute('SELECT binding FROM events WHERE id=? AND person=?', (event_id, stream)).fetchone()
        if not row or json.loads(row[0])[:2] != [session, stream]:
            raise KeyError(event_id)
        return self.acknowledge_check(row[0])

    def _suggest(self, key, branch, payload, baseline, context):
        # No video, local paths, or personal identity is sent in exported state.
        state = dict(branch=branch, source_time_s=payload['source_time_s'],
                     observation=payload['observation'], current_action=payload['current_action'],
                     event_state=payload['event']['state'], recovery=payload['event'].get('recovery_status'),
                     fall_process=payload.get('fall_process'), baseline=baseline,
                     prediction_validated=False, recent_history=context.get("history", []),
                     previous_reminder_time_s=context.get("last_cue") if context.get("last_cue", -1e9) >= 0 else None)
        body = dict(request_id=digest(key), state=state, changes_alarm=False,
                    model_status='NOT_RUN', evidence_digest=digest(payload))
        if self.model_reminders and branch == 'reminder':
            body['model_gate'] = 'rise'
        self.events.db.execute('INSERT OR IGNORE INTO care_suggestions VALUES(?,?)',
                               (key, json.dumps(body)))
        return body

    def apply_rise_reply(self, event_key, reply, *, received_at_s, stream_ended=False):
        """Apply a reply on the observation thread. The worker only runs inference."""
        entry = self.events.db.execute('SELECT body FROM care_suggestions WHERE key=?', (event_key,)).fetchone()
        if not self.model_reminders or not entry:
            raise ValueError('Unknown model reminder candidate')
        request = json.loads(entry[0])
        if request.get('model_gate') != 'rise':
            raise ValueError('Request is not an actionable rise candidate')
        if 'resolution' in request:
            return request['resolution']
        if not math.isfinite(received_at_s) or received_at_s < request['state']['source_time_s']:
            raise ValueError('Reply precedes request or has no finite arrival time')
        session, stream, *_ = json.loads(event_key)
        progress_key = json.dumps([session, stream])
        p = json.loads(self.events.db.execute('SELECT body FROM care_progress WHERE key=?',
                                              (progress_key,)).fetchone()[0])
        window = p.get('rise_window') or {}
        reason = None
        if window.get('key') != event_key:
            reason = 'candidate_replaced'
        elif window.get('ended_by'):
            reason = window['ended_by']
        elif stream_ended:
            reason = 'stream_ended'
        elif received_at_s - p['t'] > .35:
            reason = 'no_recent_observation'
        usable = (reply.get('status') == 'OK' and reply.get('question') == 'reminder_needed'
                  and type(reply.get('score')) in (int, float) and 0 <= reply['score'] <= 1)
        applied = max(p['t'], received_at_s)
        action, receipt = 'continue_observing', None
        if reason is None:
            if not usable:
                reason = 'model_unavailable'
            elif reply['score'] > .5 and p['history'][-1]['label'] != 'standing_up':
                reason = 'rise_not_currently_observed'
            elif reply['score'] > .5:
                reason, action = 'model_favors_reminder', 'simulate_reminder'
                receipt = self._execute(event_key, stream, applied, 'STAND_STEADY_REMINDER')
                p['last_cue'] = applied
                if p.get('pending_cue') and p['pending_cue']['key'] == event_key:
                    p['pending_cue']['reminded_at'] = applied
            else:
                reason = 'model_does_not_favor_reminder'
        decision = dict(action=action, reason=reason, received_at_s=received_at_s, applied_at_s=applied,
                        latest_observation_s=p['t'], window_ended_at_s=window.get('ended_at_s')
                        if window.get('key') == event_key else None, receipt=receipt)
        request.update(model_status=reply.get('status', 'UNAVAILABLE'), model_reply=reply, resolution=decision)
        with self.events.db:
            self.events.db.execute('BEGIN')
            self.events.db.execute('UPDATE care_suggestions SET body=? WHERE key=?',
                                   (json.dumps(request), event_key))
            self.events.db.execute('UPDATE care_progress SET body=? WHERE key=?', (json.dumps(p), progress_key))
        return decision

    def observe(self, session, payload):
        result = self.events.ingest(session, payload)
        receipts = []
        # Durable confirmed-event outbox is drained even on duplicate retries.
        for item in self.events.pending_notifications():
            if item['recommendation']['delayed_evidence']:
                continue  # historical review must not become a current alarm
            key = item['event_key']
            receipt = self._execute(key, item['current_event']['stream_id'],
                                    item['current_event']['last_seen'], 'FALL_ALARM')
            current = self.api.get_event(key)
            if current['processing']['version'] == 0:
                self.api.set_processing(key, 'in_review', expected_version=0,
                                        request_id=digest(['start', key]), actor='care-agent-simulation',
                                        note='模拟报警已执行；待处理，不代表已恢复或实际送达。')
            self.events.simulate_delivery(item["id"])
            receipts.append(receipt)
        if result['status'] != 'accepted':
            return dict(ingest=result, executions=receipts)
        stream, t = payload['stream_id'], payload['source_time_s']
        progress_key = json.dumps([session, stream])
        prior = self.events.db.execute('SELECT body FROM care_progress WHERE key=?', (progress_key,)).fetchone()
        p = json.loads(prior[0]) if prior else {}
        epoch = payload.get('identity', {}).get('action_epoch')
        valid = payload['observation']['observable'] is True and epoch is not None
        state = payload['event']['state']
        label = payload['current_action']['label']
        continuous = valid and p.get('epoch') == epoch and 0 < t-p.get('t', -1) <= .35
        seated = p.get('seated') if continuous else None
        last_cue = p.get('last_cue', -1e9)
        last_candidate = p.get('last_candidate', -1e9)
        event_decidable = payload['observation'].get('event_decidable') is True
        bedside = payload.get('bedside_step')
        cue = bedside is None and seated is not None and label == 'standing_up' and state == 'normal' and t-last_cue >= 30
        if self.model_reminders:
            cue = cue and event_decidable and t-last_candidate >= 30
        window = p.get('rise_window')
        model_request = None
        pending = p.get('pending_cue')
        body_cue = current_body_cue(payload) if valid and event_decidable and state == 'normal' else None
        risk_onset = (body_cue == 'candidate' and (not continuous or p.get('body_cue') != 'candidate'))
        feedback = None
        outcome = None
        if pending:
            if pending.get('reminded_at') is not None and body_cue == 'candidate' and continuous:
                pending['risk_gate'] = True
                pending.setdefault('risk_since', t)
                _settled_rise_posture(pending, 'unknown', t)
                if t - pending['risk_since'] + 1e-9 >= CHECK_HOLD_S:
                    outcome = 'persistent_visible_risk'
                elif t - pending['t'] >= 5:
                    outcome = 'observation_timeout'
            elif pending.get('model_gate') or pending.get('risk_gate'):
                pending.pop('risk_since', None)
                if not continuous:
                    outcome = 'observation_lost'
                elif state == 'confirmed':
                    outcome = 'fall_confirmed'
                elif t-pending['t'] >= 5:
                    outcome = 'observation_timeout'
                else:
                    readable = not pending.get('risk_gate') or body_cue == 'not_established'
                    posture = label if state == 'normal' and event_decidable and readable else 'unknown'
                    outcome = _settled_rise_posture(pending, posture, t)
            else:
                outcome = ('fall_confirmed' if state == 'confirmed' else
                           'observation_lost' if not continuous else
                           'observed_standing' if label == 'standing' else
                           'observation_timeout' if t-pending['t'] >= 5 else None)
            if outcome:
                feedback = dict(observed_at_s=t, outcome=outcome,
                                intervention_effect_proven=False, physically_recovered=None)
                feedback['candidate_time_s' if pending.get('model_gate') or pending.get('risk_gate') else 'cue_time_s'] = pending['t']
                if 'terminal_since_s' in pending and outcome in ('observed_standing', 'returned_to_seated'):
                    feedback['first_observed_at_s'] = pending['terminal_since_s']
                feedback['event_key'] = pending['key']
                if outcome == 'persistent_visible_risk':
                    receipt = self._execute(pending['key'], stream, t, 'REQUEST_CHECK')
                    receipts.append(receipt)
                    feedback.update(check_receipt=receipt, risk_since_s=pending['risk_since'])
                self.events.db.execute('INSERT OR REPLACE INTO care_feedback VALUES(?,?)',
                                       (pending['key'], json.dumps(feedback)))
                pending = None
        if window and not window.get('ended_by'):
            if t - last_candidate >= 5:
                window.update(ended_at_s=t, ended_by='observation_timeout')
            elif (outcome or not continuous or state != 'normal' or not event_decidable
                  or label not in ('standing_up', 'unknown', 'standing', 'seated')):
                window.update(ended_at_s=t, ended_by='rise_window_closed')
        if (bedside and bedside.get('triggered') and bedside.get('cue_time_s') == t
                and bedside.get('target_epoch') is not None and state == 'normal'):
            key = json.dumps([session, stream, bedside['target_epoch'], 'bedside-step', t])
            receipts.append(self._execute(key, stream, t, 'STAND_STEADY_REMINDER'))
        elif risk_onset and (not pending or 'reminded_at' not in pending) and t-last_cue >= 30:
            key = pending['key'] if pending else json.dumps([session, stream, epoch, 'body-risk', t])
            receipts.append(self._execute(key, stream, t, 'STAND_STEADY_REMINDER'))
            pending = dict(key=key, t=t, risk_gate=True, reminded_at=t, risk_since=t)
            last_cue = t
            if window and window['key'] == key:
                window.update(ended_at_s=t, ended_by='body_risk_reminder_issued')
        elif cue and not pending:
            key = json.dumps([session, stream, epoch, 'rise', seated])
            suggestion = self._suggest(key, 'reminder', payload, 'STAND_STEADY_REMINDER_SIMULATED', p)
            pending = dict(key=key, t=t, model_gate=self.model_reminders)
            if self.model_reminders:
                model_request = dict(event_key=key, request=suggestion)
                window = dict(key=key)
                last_candidate = t
            else:
                receipts.append(self._execute(key, stream, t, 'STAND_STEADY_REMINDER'))
                pending['reminded_at'] = t
                last_cue = t
        if state == 'suspected' and p.get('state') != 'suspected':
            self._suggest(json.dumps([session, stream, t, 'suspected']), 'alarm', payload, 'WAIT', p)
        history = [h for h in p.get('history', []) if continuous and 0 <= t-h['t'] <= 2.5]
        history.append(dict(t=t, label=label, observable=valid, event_state=state))
        next_p = dict(history=history[-32:], t=t, epoch=epoch, state=state, last_cue=last_cue, pending_cue=pending,
                      body_cue=body_cue,
                      rise_window=window, last_candidate=last_candidate,
                      seated=(seated if seated is not None else t)
                      if valid and label == 'seated' and state == 'normal' else None)
        self.events.db.execute('INSERT OR REPLACE INTO care_progress VALUES(?,?)',
                               (progress_key, json.dumps(next_p)))
        out = dict(ingest=result, executions=receipts)
        if feedback:
            out['feedback'] = feedback
        if model_request:
            out['rise_request'] = model_request
        return out

    def observe_live(self, session, stream, result):
        """Opt-in integration hook for PoseEngine; never mutates its output."""
        return self.observe(session, live_perception_payload(stream, result))

    def close(self):
        self.executor.close()
