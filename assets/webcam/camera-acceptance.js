/* Summaries of a single live camera session. Inputs contain measurements only. */
(function (root) {
  'use strict';

  const finite = Number.isFinite;
  const seconds = (later, earlier) => finite(later) && finite(earlier) ? (later - earlier) / 1000 : null;

  function mergeWindows(windows) {
    const merged = [];
    for (const [start, end] of windows.sort((a, b) => a[0] - b[0])) {
      const previous = merged.at(-1);
      if (previous && start <= previous[1]) previous[1] = Math.max(previous[1], end);
      else merged.push([start, end]);
    }
    return merged;
  }

  // Minute boundaries lie on performance.now(). Locate their camera source
  // times between actual captures. A stopped/reset source clock is never
  // replaced by an assumption that the camera advances at wall-clock speed.
  function sourceClock(started, ended, samples) {
    const points = [[started.performance_ms, started.source_time_s]];
    for (const s of samples) {
      const at = s.client_timing?.captured_performance_ms;
      if (at > started.performance_ms && at < ended.performance_ms && finite(s.t)) points.push([at, s.t]);
    }
    points.push([ended.performance_ms, ended.source_time_s]);
    points.sort((a, b) => a[0] - b[0]);
    const valid = points.every(([wall, source], i) => finite(source) && (!i ||
      (source >= points[i - 1][1] && (wall !== points[i - 1][0] || source === points[i - 1][1]))));
    return wall => {
      if (!valid) return null;
      const right = points.findIndex(point => point[0] >= wall);
      if (right < 0) return null;
      const [rWall, rSource] = points[right];
      if (rWall === wall) return rSource;
      const [lWall, lSource] = points[right - 1];
      return lSource + (rSource - lSource) * ((wall - lWall) / (rWall - lWall));
    };
  }

  function maxGap(timestamps, start, end) {
    let previous = start, longest = 0;
    for (const at of timestamps.sort((a, b) => a - b)) {
      longest = Math.max(longest, at - previous);
      previous = at;
    }
    return Math.max(longest, end - previous) / 1000;
  }

  function minuteRows(started, ended, samples) {
    const start = started.performance_ms, end = ended.performance_ms;
    const registered = samples.filter(s => finite(s.client_timing?.registered_performance_ms) &&
      s.client_timing.registered_performance_ms >= start && s.client_timing.registered_performance_ms <= end);
    const windowOf = s => s.agent?.source_window;
    const hasWindow = s => finite(windowOf(s)?.start_s) && finite(windowOf(s)?.end_s) &&
      windowOf(s).end_s >= windowOf(s).start_s;
    const known = s => s.agent?.evidence_eligible === false || (s.agent?.evidence_eligible === true && hasWindow(s));
    const windows = mergeWindows(registered.filter(s => s.agent?.evidence_eligible === true && hasWindow(s))
      .map(s => [windowOf(s).start_s, windowOf(s).end_s]));
    const allKnown = registered.every(known) && samples.every(s => finite(s.client_timing?.registered_performance_ms));
    const sourceAt = sourceClock(started, ended, samples);
    const rows = [];
    for (let lo = start; lo < end; lo += 60000) {
      const hi = Math.min(lo + 60000, end);
      const inBucket = t => t >= lo && (t < hi || (hi === end && t === hi));
      const frames = registered.filter(s => inBucket(s.client_timing.registered_performance_ms));
      const sourceLo = sourceAt(lo), sourceHi = sourceAt(hi);
      let coverage = null;
      if (finite(sourceLo) && finite(sourceHi)) coverage = windows.reduce((sum, [a, b]) =>
        sum + Math.max(0, Math.min(b, sourceHi) - Math.max(a, sourceLo)), 0);
      rows.push({
        minute: rows.length + 1, wall_start_s: (lo - start) / 1000, duration_s: (hi - lo) / 1000,
        registered_observations: frames.length,
        agent_registered_observations: frames.filter(s => s.agent?.snapshot_id).length,
        unknown_eligibility_observations: frames.filter(s => !known(s)).length,
        longest_registration_gap_s: maxGap(frames.map(s => s.client_timing.registered_performance_ms), lo, hi),
        source_start_s: sourceLo, source_end_s: sourceHi,
        eligible_window_union_source_s: allKnown ? coverage : null,
        known_eligible_window_union_source_s: coverage,
      });
    }
    return rows;
  }

  function contactLatencies(marker, alert) {
    const dom = alert.first_realtime_dom_write;
    const confirm = alert.confirmed_source_time_s;
    const monoDelay = seconds(dom?.browser_performance_ms, marker.performance_ms);
    const wallDelay = seconds(dom?.browser_time_unix_ms, marker.browser_time_unix_ms);
    const monoAck = seconds(alert.acknowledged_browser_performance_ms, dom?.browser_performance_ms);
    const wallAck = seconds(alert.acknowledged_browser_time_unix_ms, dom?.browser_time_unix_ms);
    return {
      approx_contact_to_confirmation_source_s: finite(confirm) && finite(marker.source_time_s) ? confirm - marker.source_time_s : null,
      approx_contact_to_alarm_wall_s: monoDelay ?? wallDelay,
      alarm_to_ack_wall_s: monoAck ?? wallAck,
    };
  }

  function alignAnnotations(started, ended, input, alerts) {
    const markerInRun = m => finite(m?.performance_ms) && m.performance_ms >= started.performance_ms &&
      m.performance_ms <= ended.performance_ms;
    const markers = input.filter(markerInRun).slice().sort((a, b) => a.performance_ms - b.performance_ms);
    const issues = [];
    if (markers.length !== input.length) issues.push('marker_outside_session_or_without_clock');
    const onset = a => finite(a.confirmed_source_time_s) ? a.confirmed_source_time_s : a.trigger_observed_source_time_s;
    if (alerts.some(a => !finite(onset(a)))) issues.push('alert_without_source_clock');
    const contacts = [], normals = [], usedAlerts = new Set();
    let normal = null, episode = [];

    function closeContacts(endMarker) {
      if (!episode.length) return;
      const first = episode[0];
      const validTimeline = finite(first.source_time_s) && finite(endMarker.source_time_s) &&
        endMarker.source_time_s >= first.source_time_s;
      const candidates = validTimeline ? alerts.filter(a => onset(a) >= first.source_time_s &&
        finite(onset(a)) && onset(a) <= endMarker.source_time_s) : [];
      const activeBefore = validTimeline ? alerts.filter(a => finite(onset(a)) && onset(a) < first.source_time_s &&
        (!finite(a.recovered_source_time_s) || a.recovered_source_time_s >= first.source_time_s)) : [];
      const reasons = [];
      if (!validTimeline) reasons.push('missing_or_reset_source_clock');
      if (episode.length > 1) reasons.push('contacts_without_recovery_between');
      if (activeBefore.length) reasons.push('prior_alert_active_at_marker');
      if (candidates.length > 1) reasons.push('multiple_alerts_in_episode');
      if (endMarker.kind !== 'recovered') reasons.push('followup_without_visible_recovery');
      if (issues.includes('alert_without_source_clock')) reasons.push('alert_without_source_clock');
      for (const marker of episode) {
        const single = candidates.length === 1 && !reasons.length ? candidates[0] : null;
        const match = reasons.length ? 'needs_review' : !single ? 'no_local_alert_observed' :
          single.first_realtime_dom_write ? 'single_candidate' : 'confirmed_without_realtime_display';
        const row = {
          marker, followup_end: endMarker, match_status: match, review_reasons: reasons.slice(),
          candidate_event_ids: candidates.map(a => a.event_id), prior_active_event_ids: activeBefore.map(a => a.event_id),
          alert: single, approx_contact_to_confirmation_source_s: null, approx_contact_to_alarm_wall_s: null, alarm_to_ack_wall_s: null,
        };
        if (single) {
          usedAlerts.add(single.event_id);
          Object.assign(row, contactLatencies(marker, single));
        }
        contacts.push(row);
      }
      episode = [];
    }

    function closeNormal(endMarker) {
      const complete = endMarker.kind === 'normal_end';
      const valid = finite(normal.source_time_s) && finite(endMarker.source_time_s) &&
        endMarker.source_time_s >= normal.source_time_s;
      const eventIds = valid ? alerts.filter(a => finite(onset(a)) && onset(a) >= normal.source_time_s &&
        onset(a) < endMarker.source_time_s).map(a => a.event_id) : [];
      normals.push({start: normal, end: endMarker, duration_s: seconds(endMarker.performance_ms, normal.performance_ms),
        alert_event_ids: eventIds, status: complete && valid ? 'marked_observable' : 'needs_review'});
      normal = null;
    }

    for (const m of markers) {
      if (m.kind === 'normal_end' && !normal) issues.push('normal_end_without_start');
      if (normal && ['normal_start', 'normal_end', 'visible_contact', 'unobservable', 'recovered'].includes(m.kind)) closeNormal(m);
      if (episode.length && ['recovered', 'unobservable', 'normal_start'].includes(m.kind)) closeContacts(m);
      if (m.kind === 'normal_start') normal = m;
      if (m.kind === 'visible_contact') episode.push(m);
    }
    const stop = {...ended, kind: 'session_end'};
    if (normal) closeNormal(stop);
    closeContacts(stop);
    return {contacts, normal_intervals: normals, unmatched_alert_event_ids: alerts.filter(a => !usedAlerts.has(a.event_id)).map(a => a.event_id),
      review_reasons: [...new Set(issues)]};
  }

  function summarize(acceptance, samples = [], alerts = []) {
    const started = acceptance?.started, ended = acceptance?.ended;
    let status = 'complete';
    if (!finite(started?.performance_ms)) status = 'missing_start';
    else if (!ended) status = 'in_progress';
    else if (!finite(ended.performance_ms) || ended.performance_ms < started.performance_ms) status = 'invalid_interval';
    const result = {status, minutes: [], contacts: [], normal_intervals: [], unmatched_alert_event_ids: [], review_reasons: []};
    if (status !== 'complete') return result;
    result.minutes = minuteRows(started, ended, samples);
    result.registration_time_missing_count = samples.filter(s => !finite(s.client_timing?.registered_performance_ms)).length;
    result.registered_after_end_count = samples.filter(s => s.client_timing?.registered_performance_ms > ended.performance_ms).length;
    Object.assign(result, alignAnnotations(started, ended, acceptance.markers || [], alerts));
    return result;
  }

  const api = {summarize};
  root.FallpreCameraAcceptance = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(globalThis);
