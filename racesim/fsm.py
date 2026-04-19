"""
fsm.py — Python port of motor board (v12 tuning: smoother PD, faster response).

CHANGES FROM v11:
  1. DERIVATIVE LPF. Previously raw_deriv = err - prev_err was used directly
     (clamped to ±100). Single-tick finite difference is inherently noisy —
     every time a Luna reading jitters by 10mm, the D term spikes. With
     KD=120 and speed-scaling boosting KD further at velocity, those spikes
     became servo steps of 300-500 units, producing visible waviness.
     NEW: a second LPF on the derivative itself (DERIV_LPF_ALPHA=70). Kills
     single-tick noise spikes while preserving real trend rates.
  2. KD SPEED SCALING REVERSED. Was `kd_scale = 1 + 0.4 * speed_frac` which
     INCREASED KD at high speed. Wrong direction — noise amplifies with
     speed naturally, no need to pile on. NEW: `kd_scale = 1 - 0.20 * speed_frac`
     (drops 20% at top speed).
  3. KP SCALING a bit more aggressive (0.45 → 0.50 droppage). Less P at
     high speed where car momentum does the stabilizing.
  4. FRAC_ALPHA 20 → 50. Racing-line target responds 2.5× faster to FSM
     state changes. Previously took ~10 ticks (200ms) to reach half of a
     target transition; now ~3 ticks (60ms).
  5. SV_ALPHA_CORNER 210 → 185. More servo smoothing in corners, which
     is where wobble is most visible and where fast servo motion hurts
     traction the most.
  6. APEX_RUNWAY_MAX 900 → 750. Earlier T_APEX transition gives the car
     room to set up the racing line instead of cornering from mid-turn.
  7. KP_WALL 35 → 30 and KD_WALL 120 (kept). Slight P reduction since
     the D smoothing means we can keep KD effective.
  8. T_APEX corner FF scaled by (1 - apex_speed_frac). The "KFF obstacle
     FF" in T_APEX adds servo authority based on luna-fwd disparity, but
     at the apex the Lunas DISAGREE by design (one sees near-wall), so the
     FF adds noise. Scale it down when the policy wants aggressive apex.

If you modify this file, apply the matching C changes listed in
C_PORT_CHANGES.md to RTOS_Lab6_Motor.c.
"""
from dataclasses import dataclass
from typing import Optional


# ============================================================================
# FSM state machine constants
# ============================================================================
T_STRAIGHT = 0
T_ENTRY    = 1
T_APEX     = 2
T_EXIT     = 3

TURN_NONE  = 0
TURN_LEFT  = 1
TURN_RIGHT = 2

# Thresholds
ENTRY_RUNWAY_BASE = 1500
ENTRY_CURV_MIN    = 35
APEX_RUNWAY_MAX   = 750    # was 900 — earlier apex
EXIT_RUNWAY_MIN   = 1200
EXIT_CURV_MAX     = 40
FSM_TIMEOUT_MS    = 4000

# ============================================================================
# Speed targets
# ============================================================================
MOTORPERIOD  = 10000
DStr         = 6500
DCor         = 5500
D_APEX_MIN   = 4000
D_BRAKE_MIN  = 3000

MIN_WALL_CLEARANCE_MM = 140
NOMINAL_CORRIDOR      = 800

IR_ESTOP_MM  = 30
IR_GENTLE_MM = 150

SV_CENTER = 3000
SV_LEFT   = 2400
SV_RIGHT  = 3600
SV_RANGE  = SV_RIGHT - SV_LEFT

# PD — v12 tuning
KP_WALL = 30    # was 35
KD_WALL = 120   # kept; D smoothing lets us keep authority
PID_SH  = 4
KFF     = 3
FF_MAX  = 250

SV_ALPHA_STRAIGHT = 160
SV_ALPHA_CORNER   = 185   # was 210 — more corner damping

ERR_LPF_ALPHA   = 200
DERIV_LPF_ALPHA = 70      # NEW — LPF on deriv itself; 27%/tick
DERIV_CLAMP_MM  = 100
FRAC_ALPHA      = 50      # was 20 — 2.5× faster racing-line response

# Torque vectoring
KDF = 5
MDF = 3500

# Slew
MAX_ACCEL = 400
MAX_DECEL = 2500
STEER_DEADBAND = 250

# Luna projection
FWD_PROJ = 0.8660
LAT_PROJ = 0.5000


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _get_target_frac(t_st: int, turn_dir: int, offset_frac: float) -> int:
    frac = 128
    if t_st == T_ENTRY:
        frac = 60 if turn_dir == TURN_LEFT else 196
    elif t_st == T_APEX:
        frac = 196 if turn_dir == TURN_LEFT else 60
    elif t_st == T_EXIT:
        frac = 100 if turn_dir == TURN_LEFT else 156
    return int(clamp(frac + offset_frac * 96, 0, 256))


def _vel_profile(fLvl, irF, runway, curv_mag, t_st,
                 speed_scale, brake_aggression, apex_speed_frac):
    if fLvl >= 3:
        return 0
    if irF != 0xFFFF and irF < IR_ESTOP_MM:
        return 0

    if t_st == T_APEX:
        apex_speed = int(D_APEX_MIN + (DCor - D_APEX_MIN) * apex_speed_frac)
        dropoff = ((DCor - apex_speed) * curv_mag) // 255
        base = DCor - dropoff if DCor > dropoff else 0
        if base < apex_speed:
            base = apex_speed
        if base < D_APEX_MIN:
            base = D_APEX_MIN
    elif t_st == T_ENTRY:
        trigger = int(ENTRY_RUNWAY_BASE * (1.0 + 0.5 * brake_aggression))
        eff_runway = min(runway, trigger) if runway != 0xFFFF else trigger
        brake_zone = trigger - eff_runway
        max_drop = DStr - D_BRAKE_MIN
        brake_amt = (brake_zone * curv_mag *
                     (128 + int(128 * brake_aggression))) // (255 * 255)
        brake_amt = min(brake_amt, max_drop)
        base = DStr - brake_amt
    elif t_st == T_EXIT:
        unwind = 255 - curv_mag
        base = DCor + ((DStr - DCor) * unwind) // 255
    else:  # T_STRAIGHT
        if runway != 0xFFFF and runway < ENTRY_RUNWAY_BASE:
            scale = (runway * 256) // ENTRY_RUNWAY_BASE
            base = DCor + ((DStr - DCor) * scale) // 256
        else:
            base = DStr

    if irF != 0xFFFF and irF < IR_GENTLE_MM:
        if irF <= IR_ESTOP_MM:
            return 0
        ir_pct = ((irF - IR_ESTOP_MM) * 100) // (IR_GENTLE_MM - IR_ESTOP_MM)
        base = (base * ir_pct) // 100

    base = int(base * speed_scale)
    return clamp(base, 0, MOTORPERIOD)


def _throttle_steer(b, sv, apex_speed_frac):
    d = abs(sv - SV_CENTER)
    if d <= STEER_DEADBAND:
        return b
    t = clamp((d - STEER_DEADBAND) * 256 //
              ((SV_RANGE // 2) - STEER_DEADBAND), 0, 256)
    dcor_scaled = int(DCor * (0.65 + 0.35 * apex_speed_frac))
    corner_target = min(b, dcor_scaled)
    v = b + ((corner_target - b) * t) // 256
    return clamp(v, 0, MOTORPERIOD)


def _tract_diff(duty, sv):
    dS = sv - SV_CENTER
    aD = abs(dS)
    cut = clamp(aD * KDF, 0, MDF)
    if duty < DStr // 2:
        bs = 85
    else:
        num = (duty - DStr // 2) * (85 - 38)
        bs = 85 - num // (DStr // 2)
        bs = clamp(bs, 38, 85)
    boost = (cut * bs) // 256
    tL = duty
    tR = duty
    if dS > 50:
        tL = max(0, tL - cut)
        tR = min(MOTORPERIOD, tR + boost)
    elif dS < -50:
        tR = max(0, tR - cut)
        tL = min(MOTORPERIOD, tL + boost)
    return tL, tR


@dataclass
class FSMState:
    t_st: int = T_STRAIGHT
    turn_dir: int = TURN_NONE
    state_entry_ms: int = 0
    prev_err: int = 0
    err_smoothed: float = 0.0
    deriv_smoothed: float = 0.0   # NEW in v12
    sv_smoothed: int = SV_CENTER
    cur_mot_l: int = 0
    cur_mot_r: int = 0
    smoothed_frac: float = 128.0
    prev_sensor_mode: int = 0
    frac_init: bool = False


@dataclass
class PolicyMods:
    line_offset: float = 0.0
    speed_scale: float = 1.0
    brake_aggression: float = 0.5
    apex_speed_frac: float = 0.5
    steer_bias: float = 0.0
    mode_override: float = 0.0


class FSMController:
    MAX_ACCEL = MAX_ACCEL
    MAX_DECEL = MAX_DECEL

    def __init__(self):
        self.s = FSMState()

    def reset(self):
        self.s = FSMState()

    def update_fsm(self, runway, curv_mag, curv_sign, now_ms, brake_aggression):
        s = self.s
        in_state = now_ms - s.state_entry_ms
        direction = (TURN_LEFT if curv_sign == 1
                     else TURN_RIGHT if curv_sign == 2
                     else TURN_NONE)

        if in_state > FSM_TIMEOUT_MS and s.t_st != T_STRAIGHT:
            s.t_st = T_STRAIGHT
            s.turn_dir = TURN_NONE
            s.state_entry_ms = now_ms
            return

        entry_runway = int(ENTRY_RUNWAY_BASE * (1.0 + 0.5 * brake_aggression))

        if s.t_st == T_STRAIGHT:
            if (runway < entry_runway and curv_mag > ENTRY_CURV_MIN
                    and direction != TURN_NONE):
                s.t_st = T_ENTRY
                s.turn_dir = direction
                s.state_entry_ms = now_ms
        elif s.t_st == T_ENTRY:
            if runway < APEX_RUNWAY_MAX:
                s.t_st = T_APEX
                s.state_entry_ms = now_ms
            elif curv_mag < (ENTRY_CURV_MIN // 2) and runway > entry_runway:
                s.t_st = T_STRAIGHT
                s.turn_dir = TURN_NONE
                s.state_entry_ms = now_ms
        elif s.t_st == T_APEX:
            if runway > EXIT_RUNWAY_MIN and curv_mag < (EXIT_CURV_MAX * 2):
                s.t_st = T_EXIT
                s.state_entry_ms = now_ms
        elif s.t_st == T_EXIT:
            if curv_mag < EXIT_CURV_MAX and runway > (EXIT_RUNWAY_MIN + 300):
                s.t_st = T_STRAIGHT
                s.turn_dir = TURN_NONE
                s.state_entry_ms = now_ms
            elif (curv_mag > ENTRY_CURV_MIN and direction != TURN_NONE
                  and direction != s.turn_dir):
                s.t_st = T_ENTRY
                s.turn_dir = direction
                s.state_entry_ms = now_ms

    def step(self, sensors, mods: PolicyMods, now_ms: int):
        s = self.s

        def proj(raw):
            if raw >= 0xFFFF:
                return 0xFFFF, 0xFFFF
            return int(raw * FWD_PROJ), int(raw * LAT_PROJ)

        sFwdR, sLatR = proj(sensors.luna_r_raw)
        sFwdL, sLatL = proj(sensors.luna_l_raw)

        hR = sensors.luna_r_raw < 0xFFFF and sLatR <= 1500
        hL = sensors.luna_l_raw < 0xFFFF and sLatL <= 1500

        self.update_fsm(sensors.lidar_runway, sensors.lidar_curv_mag,
                        sensors.lidar_curv_sign, now_ms,
                        mods.brake_aggression)

        # 1. Target fraction with LPF (faster response now, FRAC_ALPHA=50)
        raw_frac = _get_target_frac(s.t_st, s.turn_dir, mods.line_offset)
        if not s.frac_init:
            s.smoothed_frac = float(raw_frac)
            s.frac_init = True
        else:
            s.smoothed_frac = (FRAC_ALPHA * raw_frac +
                               (256 - FRAC_ALPHA) * s.smoothed_frac) / 256.0

        # 2. Path error based on sensor-validity mode
        mode = 2 if (hR and hL) else 1 if hR else -1 if hL else 0
        if mode == 2:
            corridor = sLatR + sLatL
            tgt_r = int((corridor * s.smoothed_frac) / 256.0)
            tgt_r = clamp(tgt_r, MIN_WALL_CLEARANCE_MM,
                          corridor - MIN_WALL_CLEARANCE_MM)
            raw_err = int(sLatR - tgt_r)
        elif mode == 1:
            tgt_r = int((NOMINAL_CORRIDOR * s.smoothed_frac) / 256.0)
            tgt_r = clamp(tgt_r, MIN_WALL_CLEARANCE_MM,
                          NOMINAL_CORRIDOR - MIN_WALL_CLEARANCE_MM)
            raw_err = int(sLatR - tgt_r)
        elif mode == -1:
            tgt_l = int((NOMINAL_CORRIDOR * (256.0 - s.smoothed_frac)) / 256.0)
            tgt_l = clamp(tgt_l, MIN_WALL_CLEARANCE_MM,
                          NOMINAL_CORRIDOR - MIN_WALL_CLEARANCE_MM)
            raw_err = int(tgt_l - sLatL)
        else:
            raw_err = 0

        # Reset both LPFs on sensor-mode change
        if mode != s.prev_sensor_mode:
            s.err_smoothed = float(raw_err)
            s.deriv_smoothed = 0.0
            s.prev_err = raw_err
        s.prev_sensor_mode = mode

        # 3. LPF err
        s.err_smoothed = (ERR_LPF_ALPHA * raw_err +
                          (256 - ERR_LPF_ALPHA) * s.err_smoothed) / 256.0
        err = int(s.err_smoothed)

        # 4. DERIV: raw diff → clamp → LPF (this is the v12 change)
        raw_deriv = err - s.prev_err
        raw_deriv = clamp(raw_deriv, -DERIV_CLAMP_MM, DERIV_CLAMP_MM)
        s.deriv_smoothed = (DERIV_LPF_ALPHA * raw_deriv +
                            (256 - DERIV_LPF_ALPHA) * s.deriv_smoothed) / 256.0
        deriv = int(s.deriv_smoothed)
        s.prev_err = err

        # 5. Speed-scheduled PD — BOTH gains drop with speed now
        duty_avg = (s.cur_mot_l + s.cur_mot_r) // 2
        speed_q8 = (duty_avg * 256) // MOTORPERIOD
        kp_scale_256 = 256 - (50 * speed_q8) // 100    # drops 50% at top (was 45%)
        kd_scale_256 = 256 - (20 * speed_q8) // 100    # drops 20% at top (was +40%)
        kp_eff = (KP_WALL * kp_scale_256) >> 8
        kd_eff = (KD_WALL * kd_scale_256) >> 8
        pid = (kp_eff * err + kd_eff * deriv) >> PID_SH

        # 6. Obstacle FF + apex corner FF
        obst_ff = 0
        hFR = sFwdR < 0xFFFF and sFwdR <= 3000
        hFL = sFwdL < 0xFFFF and sFwdL <= 3000
        if hFR and hFL:
            fm = min(sFwdR, sFwdL)
            div = sFwdR - sFwdL
            if fm < 400 and abs(div) > 150:
                obst_ff = int(clamp(div / 2, -250, 250))
        elif hFR and not hFL:
            if sFwdR < 300:
                obst_ff = -int(clamp((300 - sFwdR) / 2, 0, 200))
        elif hFL and not hFR:
            if sFwdL < 300:
                obst_ff = int(clamp((300 - sFwdL) / 2, 0, 200))

        ff = obst_ff
        # Apex FF scaled DOWN when policy wants aggressive apex — at the
        # apex, Lunas disagree by design (one is near the wall), so this FF
        # was adding noise. Scale by (1 - apex_speed_frac) so aggressive
        # apex gets less FF contention.
        if s.t_st == T_APEX and hFR and hFL:
            apex_ff_scale = 1.0 - 0.6 * mods.apex_speed_frac
            apex_ff_raw = int(clamp(((sFwdR - sFwdL) * KFF) >> 3,
                                    -FF_MAX, FF_MAX))
            ff += int(apex_ff_raw * apex_ff_scale)

        # 7. Steer bias + servo smoothing
        rl_bias_units = int(mods.steer_bias * 600.0)
        tgt = clamp(SV_CENTER - pid - ff - rl_bias_units, SV_LEFT, SV_RIGHT)
        sv_alpha = SV_ALPHA_STRAIGHT if s.t_st == T_STRAIGHT else SV_ALPHA_CORNER
        s.sv_smoothed = (sv_alpha * tgt +
                         (256 - sv_alpha) * s.sv_smoothed) // 256
        sv_out = clamp(s.sv_smoothed, SV_LEFT, SV_RIGHT)

        # 8. Velocity profile
        fLvl = 3 if (sensors.ir_front < 0xFFFF
                     and sensors.ir_front < IR_ESTOP_MM) else 0

        base_duty = _vel_profile(
            fLvl, sensors.ir_front,
            sensors.lidar_runway, sensors.lidar_curv_mag, s.t_st,
            mods.speed_scale, mods.brake_aggression, mods.apex_speed_frac,
        )

        # 9. Torque coupling + vectoring + slew
        if base_duty == 0:
            s.cur_mot_l = max(0, s.cur_mot_l - self.MAX_DECEL)
            s.cur_mot_r = max(0, s.cur_mot_r - self.MAX_DECEL)
        else:
            coupled = _throttle_steer(base_duty, sv_out, mods.apex_speed_frac)
            tL, tR = _tract_diff(coupled, sv_out)

            def slew(cur, tgt_):
                if cur < tgt_:
                    return min(tgt_, cur + self.MAX_ACCEL)
                return max(tgt_, cur - self.MAX_DECEL)

            s.cur_mot_l = slew(s.cur_mot_l, tL)
            s.cur_mot_r = slew(s.cur_mot_r, tR)
            s.cur_mot_l = clamp(s.cur_mot_l, 0, MOTORPERIOD)
            s.cur_mot_r = clamp(s.cur_mot_r, 0, MOTORPERIOD)

        # 10. Convert to dynamics model commands
        avg_duty = (s.cur_mot_l + s.cur_mot_r) / 2.0
        throttle_cmd = avg_duty / MOTORPERIOD
        steer_cmd = (sv_out - SV_CENTER) / (SV_RANGE / 2)

        return throttle_cmd, steer_cmd