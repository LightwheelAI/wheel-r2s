"""Measure v1 scoring features on a trusted, complete Newton replay."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .geometry import BASE_GRIP_CENTER, landmarks_and_dimensions
from .submission import CONTROL_DT, CONTROL_STEPS, ROOT, TOOL

MOUTH = "socket_mouth_center"
SHOULDER = "socket_shoulder_center"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def project(camera, frame, points):
    intrinsics = camera["intrinsics"]
    matrix = np.array([[intrinsics["fx"], 0, intrinsics["cx"]],
                       [0, intrinsics["fy"], intrinsics["cy"]], [0, 0, 1]])
    extrinsics = camera["frames"][str(frame)]
    xyz = points @ np.asarray(extrinsics["R_w2c"]).T + extrinsics["t_w2c"]
    homogeneous = xyz @ matrix.T
    return homogeneous[:, :2] / homogeneous[:, 2, None], xyz[:, 2]


def angle(a, b):
    cosine = abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.degrees(np.arccos(np.clip(cosine, 0, 1))))


def sustained(predicate, window, start=0):
    block=predicate[start:].astype(int)
    if len(block)<window:
        return None
    hits=np.flatnonzero(np.convolve(block,np.ones(window,int),"valid")==window)
    return int(hits[0]+start) if len(hits) else None


def score_ratio(value, scale):
    return max(0.,1-value/scale) if value is not None else 0.


def measure_events(tool, screw, landmarks, reference, times, tool_scale):
    rt=Rotation.from_quat(tool[:,3:])
    rs=Rotation.from_quat(screw[:,3:])
    delta=tool[:,:3]+rt.apply(landmarks[0]+[.0036 * tool_scale,0,0])-screw[:,:3]-rs.apply([.014,0,0])
    gap=np.linalg.norm(delta,axis=1)
    axial=np.einsum("ij,ij->i",delta,rs.apply([1.,0,0]))
    params=reference["events"]
    window=params["sustain_steps"]
    displacement=np.linalg.norm(tool[:,:3]-tool[0,:3],axis=1)
    lift=tool[:,2]-tool[0,2]
    start=sustained(displacement>params["pickup_start_delta_m"],window)
    up=sustained(lift>params["pickup_lift_m"],window,0 if start is None else start)
    near=None if up is None else sustained(gap<=params["alignment_gap_m"],window,up)
    away=None if near is None else sustained(axial>=params["retreat_start_axial_m"],window,near+window)
    clear=None if away is None else sustained(axial>=params["retreat_end_axial_m"],window,away)
    return gap,axial,lift,[None if i is None else float(times[i]) for i in (start,up,near,away,clear)]


def completion(tool, screw, gap, axial, lift, result, reference, times, states):
    params=reference["completion"]
    details=result.get("validation",{})
    check=details.get("checks",{})
    grip_ok = check.get("grip_point_drift_under_20_mm")
    raised = np.flatnonzero(lift > params["lift_m"])
    if len(raised) and "palm" in states[0]:
        start = raised[0]
        palm = np.asarray([s["palm"] for s in states[start:]])
        grip = Rotation.from_quat(tool[start:, 3:]).apply(
            np.asarray(BASE_GRIP_CENTER) * result["tool_scale"]
        ) + tool[start:, :3]
        in_palm = Rotation.from_quat(palm[:, 3:]).inv().apply(grip - palm[:, :3])
        grip_ok = np.linalg.norm(in_palm - in_palm[0], axis=1).max() < params["grip_drift_m"]
    held = grip_ok and details.get("carried_distance_m", 0) > params["carry_m"]
    pickup=bool(held and np.max(lift)>params["lift_m"])
    rs=Rotation.from_quat(screw[:,3:])
    close=np.flatnonzero(gap<=params["engagement_proxy_gap_m"])
    intervals=np.split(close,np.flatnonzero(np.diff(close)>1)+1)
    near_window=max(intervals,key=len)
    evidence=None
    if len(near_window)>=reference["events"]["sustain_steps"]:
        a,b=near_window[0],near_window[-1]
        twist=(rs[a].inv()*rs[b]).as_rotvec()
        d=rs[a].inv().apply(screw[b,:3]-screw[a,:3])
        evidence={
            "start_s":float(times[a]),"end_s":float(times[b]),
            "tightening_deg":float(-np.degrees(twist[0])),
            "pitch_residual_mm":float(1000*abs(d[0]-twist[0]*.0015/(2*np.pi))),
            "lateral_mm":float(1000*np.linalg.norm(d[1:])),
            "tilt_deg":float(np.degrees(np.linalg.norm(twist[1:])))
        }
    engaged=bool(evidence and evidence["tightening_deg"]>=params["engagement_proxy_twist_deg"]
                 and evidence["pitch_residual_mm"]<.1)
    turn=bool(engaged and params["stroke_min_deg"]<=evidence["tightening_deg"]<=params["stroke_max_deg"]
              and evidence["lateral_mm"]<.5 and evidence["tilt_deg"]<3)
    retreat=bool(engaged and axial[-1]>params["withdraw_axial_m"])
    return {"scores":{"pick_and_carry":5*pickup,"engagement":5*engaged,"tightening":8*turn,"withdrawal":2*retreat},
            "evidence_window":evidence,"closest_gap_mm":1000*float(gap.min()),
            "final_axial_clearance_mm":1000*float(axial[-1]),
            "engagement_evidence":"proximal screw motion and pitch; no contact records in this replay"}


def measure_track(reference, landmarks, translation_track, rotations, times, events):
    reg = reference["registration"]
    frozen = reference["sim_to_capture"]
    r,t=np.array(frozen["rot_sim_to_capture"]),np.array(frozen["translation_sim_to_capture"])
    features={MOUTH:(0,),SHOULDER:(1,),"handle_axis":(3,2),"socket_axis":(0,1)}
    scales=reference["zero_score_scales"]
    segments={}
    for index,(phase,rows) in enumerate(reference["phases"].items()):
        low,high=events[index:index+2]
        real_start,real_end=reference["reference_knots"][index:index+2]
        valid=low is not None and high is not None and low<high
        samples=[]
        for row in rows:
            frame=row["frame"]
            result={"frame":frame}
            if valid:
                sim_s=float(low+(high-low)*(frame-real_start)/(real_end-real_start))
                xyz=np.array([np.interp(sim_s,times,translation_track[:,i]) for i in range(3)])
                p=(rotations(sim_s).apply(landmarks)+xyz)@r.T+t
                transform=reg[str(frame)]
                rr,tt=np.array(transform["R_reference_to_raw"]),transform["t_reference_to_raw"]
                raw=p@rr.T+tt
                camera = reference["camera"]
                result["sim_s"]=sim_s
            for name in ("position","direction"):
                if name not in row:
                    continue
                observation=row[name]
                kind=observation["kind"]
                ids=list(features[observation["feature"]])
                errors=[]
                if valid and kind=="point_3d_mm":
                    errors=[float(1000*np.linalg.norm(p[ids[0]]-observation["xyz_m"]))]
                elif valid and kind=="axis_3d_deg":
                    errors=[angle(p[ids[1]]-p[ids[0]],np.array(observation["direction"]))]
                elif valid:
                    for view,uv in observation["label_pixels"].items():
                        candidate, depth = project(camera[view], frame, raw[ids])
                        if min(depth)<=0:
                            errors.append(None)
                        elif name=="position":
                            errors.append(float(np.linalg.norm(candidate[0]-uv)))
                        else:
                            label=np.asarray(uv)
                            errors.append(angle(candidate[1]-candidate[0],label[1]-label[0]))
                result[name]={
                    "kind":kind,"feature":observation["feature"],"errors":errors,
                    "fraction":mean(score_ratio(error,scales[kind]) for error in errors) if errors else 0.,
                }
            samples.append(result)
        stage_scores={k:5*mean(row[k]["fraction"] for row in samples if k in row) for k in ("position","direction")}
        segments[phase]={"component_scores":stage_scores,"frames":samples,"total":sum(stage_scores.values())}
    return segments



def score_replay(reference_file, replay_dir):
    reference = read(reference_file)
    if reference["schema"] != "wheel-r2s.judge-reference.v1":
        raise ValueError("Expected the v1 reference pack")
    result = read(replay_dir / "result.json")
    if (not result["completed"] or not result["full_trajectory"]
            or result["steps"] != CONTROL_STEPS or result["control_dt"] != CONTROL_DT):
        raise ValueError("A complete fixed-budget Newton replay is required")
    states_path = replay_dir / "states.json"
    states = read(states_path)
    times = np.asarray([s["time_s"] for s in states])
    if len(times) != CONTROL_STEPS + 1 or not np.allclose(times, np.arange(len(times)) * CONTROL_DT):
        raise ValueError("Replay times or sample count do not match the control contract")
    tool, screw = (np.asarray([s[k] for s in states]) for k in ("tool", "screw"))
    if not np.isfinite(tool).all() or not np.isfinite(screw).all():
        raise ValueError("Non-finite measured state")
    asset = replay_dir / "calibrated.usd"
    if not asset.is_file():
        asset = ROOT / TOOL
    tool_sha = digest(asset)
    if result["tool_sha256"] != tool_sha:
        raise ValueError("Scored geometry differs from the replay asset")
    landmarks, dimensions = landmarks_and_dimensions(asset)
    size = [dict(d, sim_mm=float(sim_mm), score=d["weight"] *
                 score_ratio(abs(float(sim_mm) - d["median_mm"]), d["median_mm"]))
            for d,sim_mm in zip(reference["size"], dimensions, strict=True)]
    gap, axial, lift, events = measure_events(tool, screw, landmarks, reference, times, result["tool_scale"])
    trajectory = measure_track(reference, landmarks, tool[:, :3],
                               Slerp(times, Rotation.from_quat(tool[:, 3:])), times, events)
    physical = completion(tool, screw, gap, axial, lift, result, reference, times, states)
    scores = {
        "size": sum(d["score"] for d in size),
        "trajectory": sum(segment["total"] for segment in trajectory.values()),
        "completion": sum(physical["scores"].values()),
    }
    return {
        "reference_sha256": digest(reference_file), "states_sha256": digest(states_path),
        "tool_sha256": tool_sha, "actions_sha256": result["actions_sha256"], "replay_steps": result["steps"],
        "sim_knots_s": events, "size": size, "trajectory": trajectory, "completion": physical,
        "scores": scores, "total": sum(scores.values()),
    }


def summary(report):
    return {k: report[k] for k in ("scores", "total")} | {
        "phase_scores": {name: phase["total"] for name, phase in report["trajectory"].items()},
        "completion_scores": report["completion"]["scores"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    args = parser.parse_args()
    report = score_replay(args.reference, args.replay)
    (args.replay / "score.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary(report), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
