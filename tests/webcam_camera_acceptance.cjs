'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const {summarize} = require('../assets/webcam/camera-acceptance.js');
const clock = s => ({performance_ms:s*1000,source_time_s:s,browser_time_unix_ms:1700000000000+s*1000});
const session = (duration, markers=[]) => ({started:clock(0),ended:clock(duration),markers});
const sample = (t, start, end, registered=t) => ({t,client_timing:{captured_performance_ms:t*1000,registered_performance_ms:registered*1000},agent:{snapshot_id:String(t),evidence_eligible:true,source_window:{start_s:start,end_s:end}}});
test('minute boundaries include empty tails and union overlapping source windows once',()=>{
 const result=summarize(session(125),[sample(59,57,59),sample(61,58,61),sample(62,60,62)]);
 assert.deepEqual(result.minutes.map(r=>r.duration_s),[60,60,5]);
 assert.deepEqual(result.minutes.map(r=>r.registered_observations),[1,2,0]);
 assert.deepEqual(result.minutes.map(r=>r.eligible_window_union_source_s),[3,2,0]);
 assert.equal(result.minutes[2].longest_registration_gap_s,5);
 assert.equal(result.minutes[0].longest_registration_gap_s,59);
});
test('late responses and unknown eligibility never inflate measured coverage',()=>{
 const result=summarize(session(60),[sample(59,57,59,61),{t:1,client_timing:{captured_performance_ms:1000,registered_performance_ms:1100}}]);
 assert.equal(result.registered_after_end_count,1);
 assert.equal(result.minutes[0].registered_observations,1);
 assert.equal(result.minutes[0].eligible_window_union_source_s,null);
 assert.equal(result.minutes[0].longest_registration_gap_s,58.9);
});
test('contact, alarm and acknowledgement align with monotonic clocks',()=>{
 const markers=[{kind:'visible_contact',...clock(10)},{kind:'recovered',...clock(15)}];
 const alert={event_id:'a',confirmed_source_time_s:11,first_realtime_dom_write:{browser_performance_ms:11200},acknowledged_browser_performance_ms:12000};
 const result=summarize(session(20,markers),[],[alert]);
 assert.equal(result.contacts[0].match_status,'single_candidate');
 assert.equal(result.contacts[0].approx_contact_to_alarm_wall_s,1.2);
 assert.equal(result.contacts[0].alarm_to_ack_wall_s,.8);
 assert.equal(summarize(session(20,markers),[],[alert,{...alert,event_id:'b'}]).contacts[0].match_status,'needs_review');
 assert.equal(summarize(session(20,[markers[0]]),[],[]).contacts[0].match_status,'needs_review');
});
test('permission wait and source resets cannot manufacture observation duration',()=>{
 assert.equal(summarize({started:null}).status,'missing_start');
 assert.equal(summarize({started:clock(1)}).status,'in_progress');
 const result=summarize({...session(60),ended:{...clock(60),source_time_s:-1}},[sample(1,0,1)]);
 assert.equal(result.minutes[0].eligible_window_union_source_s,null);
});
