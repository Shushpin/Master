#!/usr/bin/env python3
"""Compare source AVI decoding with IPN HandS's documented fps=30 timeline."""
from __future__ import annotations
import csv, json, subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'audit'
VIDEO_DIR = ROOT / 'data' / 'raw' / 'videos' / 'videos'

def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))
def write_csv(path, rows):
    cols=[]
    for row in rows:
        for key in row:
            if key not in cols: cols.append(key)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols); w.writeheader(); w.writerows(rows)
def probe_and_filter(video_id, expected):
    path=VIDEO_DIR/f'{video_id}.avi'
    probe=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_frames,nb_read_frames,r_frame_rate,avg_frame_rate','-of','json',str(path)],capture_output=True,text=True)
    probe_error=probe.stderr.strip()
    meta={}
    if probe.returncode==0:
        streams=json.loads(probe.stdout).get('streams',[])
        if streams: meta=streams[0]
    ff=subprocess.run(['ffmpeg','-v','warning','-i',str(path),'-vf','fps=30','-progress','pipe:1','-f','null','-'],capture_output=True,text=True)
    vals=[x.partition('=')[2] for x in ff.stdout.splitlines() if x.startswith('frame=')]
    filtered=int(vals[-1]) if vals and vals[-1].isdigit() else None
    nb_frames=meta.get('nb_frames'); nb_read=meta.get('nb_read_frames')
    nb_frames=int(nb_frames) if str(nb_frames or '').isdigit() else None
    nb_read=int(nb_read) if str(nb_read or '').isdigit() else None
    return {'video_id':video_id,'expected_ipnhands_fps30_frames':expected,'ffmpeg_fps30_output_frames':filtered,'fps30_timeline_match':filtered==expected,'ffprobe_stream_nb_frames':nb_frames,'ffprobe_decoded_nb_read_frames':nb_read,'ffprobe_reported_vs_decoded_delta':None if nb_frames is None or nb_read is None else nb_frames-nb_read,'raw_decode_differs_from_fps30_timeline':nb_read != filtered if nb_read is not None and filtered is not None else None,'r_frame_rate':meta.get('r_frame_rate',''),'avg_frame_rate':meta.get('avg_frame_rate',''),'ffprobe_returncode':probe.returncode,'ffmpeg_returncode':ff.returncode,'ffprobe_error':probe_error,'ffmpeg_warnings':ff.stderr.strip()[:3000]}

def main():
    counts={r['video']:int(r['frames_ipnhands']) for r in read_csv(ROOT/'data/annotations/frame_counts.csv')}
    ids=sorted(p.stem for p in VIDEO_DIR.glob('*.avi'))
    rows=[None]*len(ids)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures={pool.submit(probe_and_filter,vid,counts.get(vid,0)):i for i,vid in enumerate(ids)}
        for n,f in enumerate(as_completed(futures),1):
            rows[futures[f]]=f.result()
            if n%20==0 or n==len(ids): print(f'ffprobe + fps=30 timeline: {n}/{len(ids)}',flush=True)
    write_csv(OUT/'video_timeline_validation.csv',rows)
    # Make the primary CSV distinguish raw AVI counts from the annotated HandS timeline.
    primary=read_csv(OUT/'video_validation.csv'); by={r['video_id']:r for r in rows}
    raw_decoded_by_id={r['video_id']:r.get('decoded_frames','') for r in primary}
    for r in primary:
        v=by[r['video_id']]
        r.update({k:v[k] for k in ('ffmpeg_fps30_output_frames','fps30_timeline_match','ffprobe_stream_nb_frames','ffprobe_decoded_nb_read_frames','ffprobe_reported_vs_decoded_delta','r_frame_rate','avg_frame_rate','ffprobe_returncode','ffmpeg_returncode')})
        codes=[]
        if r['opened']!='True' and r['opened']!='true': codes.append('cannot_open')
        if int(r['opencv_reported_frames']) != int(r['decoded_frames']): codes.append('opencv_reported_vs_actual_decode_mismatch')
        if v['ffprobe_returncode']!=0 or v['ffmpeg_returncode']!=0: codes.append('ffmpeg_probe_or_filter_error')
        if v['ffprobe_reported_vs_decoded_delta'] not in (None,0): codes.append('ffprobe_container_vs_decode_count_mismatch')
        if v['fps30_timeline_match'] is False: codes.append('fps30_output_vs_ipnhands_expected_mismatch')
        r['video_issue_codes']=';'.join(codes)
        r['frame_count_difference_decoded_minus_expected']='N/A_raw_frames_are_different_timeline'
    write_csv(OUT/'video_validation.csv',primary)
    # Recalculate only comparisons against the correct 30-fps filtered timeline.
    ann=read_csv(OUT/'annotation_validation.csv')
    for r in ann:
        n=by[r['video_id']]['ffmpeg_fps30_output_frames']
        # Use source annotations, preserving 1-based inclusive end frame semantics.
        p=ROOT/'data/annotations/temporal_annotations'/f"{r['video_id']}.txt"
        ends=[]
        for line in p.read_text(encoding='utf-8-sig').splitlines():
            if line.strip():
                parts=[x.strip() for x in line.split(',')]
                if len(parts)==3:
                    try: ends.append(int(parts[2]))
                    except ValueError: pass
        r['segments_extending_past_decoded_video_raw']='N/A_raw timeline not comparable'
        r['segments_extending_past_fps30_filtered_video']=sum(end>n for end in ends) if n is not None else 'N/A'
    write_csv(OUT/'annotation_validation.csv',ann)
    # Correct segment manifest status while retaining original information in separate raw field.
    manifest=read_csv(OUT/'dataset_manifest.csv')
    for r in manifest:
        v=by[r['video_id']]
        r['video_frames_decoded_raw']=raw_decoded_by_id.get(r['video_id'],'')
        r['video_frames_decoded']=v['ffmpeg_fps30_output_frames'] if v['ffmpeg_fps30_output_frames'] is not None else 'N/A'
        st=[]
        if int(r['start_frame'])<1 or int(r['end_frame'])<int(r['start_frame']) or int(r['end_frame'])>int(r['frames_ipnhands_expected']): st.append('invalid_annotation_interval')
        if v['ffmpeg_fps30_output_frames'] is None or int(r['end_frame'])>int(v['ffmpeg_fps30_output_frames']): st.append('extends_past_fps30_filtered_timeline')
        r['segment_validation_status']='ok' if not st else ';'.join(st)
        r['video_validation_status']=v['fps30_timeline_match']
    write_csv(OUT/'dataset_manifest.csv',manifest)
    summary=json.loads((OUT/'full_audit_summary.json').read_text())
    issues=[r for r in primary if r['video_issue_codes']]
    summary['video_issue_count']=len(issues); summary['video_issues']=issues
    summary['timeline_validation']={'method':'ffmpeg fps=30 output compared with frame_counts.csv frames_ipnhands','matched_count':sum(r['fps30_timeline_match'] is True for r in rows),'mismatch_count':sum(r['fps30_timeline_match'] is False for r in rows),'probe_or_filter_errors':sum(r['ffmpeg_returncode']!=0 or r['ffprobe_returncode']!=0 for r in rows),'source':'reference/IPN-hand-master/README_HandS.md (frame extraction protocol)'}
    (OUT/'full_audit_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary['timeline_validation'],indent=2))
    print('videos with raw decode / metadata / timeline warnings:',len(issues))
if __name__=='__main__': main()
