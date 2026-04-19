/* RTOS_Lab6_Motor.c — MOTOR BOARD v11 (LIDAR-CAN FIX)
 *
 * CHANGES FROM v10:
 *   1. FIXED: Motor board now receives CAN_LIDAR_ID (0x102) from sensor v7.
 *      Previously ignored that CAN ID entirely and fabricated curvature
 *      from Luna forward disparity, which can't see corners until the car
 *      is already at the apex. Now uses the sensor board's 60-ray weighted
 *      arc lidar curvature and 90-ray runway — same signals the Python sim
 *      was trained against.
 *   2. LIDAR VALIDITY TIMEOUT: 200ms without a 0x102 packet → lidar_valid=0.
 *      When invalid, runway/curv are forced to "no corner detected" so FSM
 *      holds T_STRAIGHT, and base_duty is capped at 40% of DStr (limp mode).
 *      Better to crawl than crash.
 *   3. DStr DEFAULT 8500 → 6500. Sim traction model was optimistic vs real
 *      concrete. Ramp back up in 500-unit increments after base FSM works.
 *   4. UART DIAGNOSTIC DUMP at 2 Hz on the main UART. One line shows:
 *      FSM state, turn direction, runway, curvature, sensor mode, lat R/L,
 *      error, servo, duty, lidar_valid flag. Critical for debugging blind.
 *   5. Luna-disparity curvature fabrication block DELETED. No fallback to
 *      garbage data — limp mode is a better fail state.
 *   6. g_lidar_* globals now reflect CAN-received values (for future RL
 *      policy consistency with the sim's observation space).
 *
 * DIAGNOSTIC LINE FORMAT (read in a UART terminal @ 115200 8N1):
 *   [STR N run=2145 crv=12/0 md=2 R=180 L=620 e=+45 sv=3012 d=6200 lid=1]
 *   ^--^ ^ ^------^ ^-----^-^ ^--^ ^---^ ^---^ ^---^  ^----^ ^---^ ^---^
 *   state dir runway mag sign mode latR latL err servo duty  lidar_valid
 *
 * If lid=0 persists: sensor board isn't sending 0x102, or CAN bus issue.
 * Verify: power sensor board, confirm its LCD shows live Run= and Crv=,
 * check CAN termination resistors, confirm both boards on same baud.
 *
 * RL POLICY STATUS: Still disabled by default (POLICY_ENABLED 0). Base
 * FSM first, policy later. Don't enable until base FSM corners cleanly.
 */

#include <ti/devices/msp/msp.h>
#include "../inc/LaunchPad.h"
#include "../RTOS_Labs_common/ADC.h"
#include "../inc/Clock.h"
#include "../RTOS_Labs_common/ST7735_SDC.h"
#include "../RTOS_Labs_common/RTOS_UART.h"
#include "../RTOS_Labs_common/Interpreter.h"
#include "../RTOS_Labs_common/IRDistance.h"
#include "../RTOS_Labs_common/LPF.h"
#include "../RTOS_Labs_common/DFT16.h"
#include "../RTOS_Labs_common/TFLuna2.h"
#include "../RTOS_Labs_common/OS.h"
#include "../RTOS_Labs_common/eDisk.h"
#include "../RTOS_Labs_common/eFile.h"
#include "../RTOS_Labs_common/heap.h"
#include "../RTOS_Labs_common/esp8266.h"
#include "../RTOS_Labs_common/CAN.h"
#include "../RTOS_Labs_common/PWMA0.h"
#include "../RTOS_Labs_common/PWMA1.h"
#include "../RTOS_Labs_common/PWMG6.h"
#include "../inc/policy_inference.h"
#include <stdio.h>

/* ============================ RL TOGGLE ============================ */
#define POLICY_ENABLED  0

/* ============================ CAN IDs ============================ */
#define CAN_ESTOP_ID  0x0FF
#define CAN_DIST_ID   0x100
#define CAN_LAT_ID    0x101
#define CAN_LIDAR_ID  0x102    /* NEW in v11 — was ignored in v10 */

#define LV_CLEAR 0
#define LV_SLOW  1
#define LV_BRAKE 2
#define LV_ESTOP 3
#define LV_DEAD  4
#define F_RV (1<<0)
#define F_LV (1<<1)
#define F_IV (1<<2)
#define F_FW (1<<3)
#define F_CLOSING (1<<4)
#define F_OPENING (1<<5)
#define F_BFL (1<<6)
#define F_BFR (1<<7)

#define LIDAR_TIMEOUT_MS  200   /* NEW — invalidate lidar if stale */
#define LIMP_DUTY_FRAC    40    /* NEW — % of DStr allowed when lidar dead */

/* ============================ PWM ============================ */
#define MOTORPERIOD 10000
#define SERVOPERIOD 40000
#define SV_CENTER 3000
#define SV_LEFT   2400
#define SV_RIGHT  3600
#define SV_RANGE  (SV_RIGHT-SV_LEFT)

/* ============================ SPEEDS ============================
 * DStr 8500 → 6500. Once base FSM is proven IRL, ramp up 500 at a time. */
static uint32_t DStr       = 6500;
static uint32_t DCor       = 5500;
static uint32_t D_APEX_MIN = 4000;
static uint32_t D_BRAKE_MIN = 3000;
static uint32_t DBak       = 5500;
static uint32_t KDf        = 5;
static uint32_t MDf        = 3500;
static uint32_t IsCarpet   = 0;

/* ============================ FSM ============================ */
#define T_STRAIGHT  0
#define T_ENTRY     1
#define T_APEX      2
#define T_EXIT      3

#define TURN_NONE   0
#define TURN_LEFT   1
#define TURN_RIGHT  2

#define ENTRY_RUNWAY_BASE   1500
#define ENTRY_CURV_MIN        35
#define APEX_RUNWAY_MAX      900
#define EXIT_RUNWAY_MIN     1200
#define EXIT_CURV_MAX         40
#define FSM_TIMEOUT_MS      4000

#define MIN_WALL_CLEARANCE_MM  140
#define NOMINAL_CORRIDOR       800

/* ============================ PD ============================ */
#define KP_WALL        35
#define KD_WALL       120
#define PID_SH          4
#define KFF             3
#define FF_MAX        250

#define SV_ALPHA_STRAIGHT  160
#define SV_ALPHA_CORNER    210

#define ERR_LPF_ALPHA      200
#define DERIV_CLAMP_MM     100
#define FRAC_ALPHA          20

/* ============================ IR ============================ */
#define IR_ESTOP_MM   30
#define IR_GENTLE_MM 150

/* ============================ Motor smoothing ============================ */
#define MAX_ACCEL 400
#define MAX_DECEL 2500
#define STEER_DEADBAND 250
#define ACCEL_ALPHA 192
#define DECEL_ALPHA 192
#define BRAKE_ALPHA 240
#define EMA_SNAP 100

#define BUMP_DEBOUNCE 3
#define BACKUP_MS  600
#define BRAKE_MS   80
#define POST_MS    200
#define LOCKOUT_TICKS 80

#define CTRL_MS  20
#define POLICY_MS 50

#define LN_LAT_Q10  512   /* sin(30°) * 1024 */

/* ============================ GLOBALS ============================ */
uint32_t Running,NumCreated,NumProcessCreated,DataLost;
uint32_t FilterWork,FilterOutput,Distance,Checks,ChecksWork;
Sema4_t LCDFree;
#define PERIOD TIME_1MS
uint32_t MaxJitter3;
#define JITTERSIZE3 1024
uint32_t const JitterSize3=JITTERSIZE3;
uint32_t JitterHistogram3[JITTERSIZE3]={0,};

volatile uint16_t g_luna_r_raw_mm = 0xFFFF;
volatile uint16_t g_luna_l_raw_mm = 0xFFFF;
volatile uint16_t g_ir_front_mm   = 0xFFFF;
volatile uint16_t g_lidar_runway_mm = 0xFFFF;
volatile uint8_t  g_lidar_curv_mag = 0;
volatile uint8_t  g_lidar_curv_sign = 0;
volatile uint8_t  g_bump_fl = 0;
volatile uint8_t  g_bump_fr = 0;
volatile uint8_t  g_fsm_t_st = T_STRAIGHT;
volatile uint8_t  g_fsm_turn_dir = TURN_NONE;

uint32_t Timing_GetMicros(void){ static uint32_t c=0; return c++; }
void Jitter3_Init(void){for(int i=0;i<(int)JitterSize3;i++)JitterHistogram3[i]=0;MaxJitter3=0;}

void Logic_Init(void){
  IOMUX->SECCFG.PINCM[PA8INDEX]=0x00000081;
  IOMUX->SECCFG.PINCM[PA9INDEX]=0x00000081;
  IOMUX->SECCFG.PINCM[PA16INDEX]=0x00000081;
  IOMUX->SECCFG.PINCM[PB4INDEX]=0x00000081;
  IOMUX->SECCFG.PINCM[PB1INDEX]=0x00000081;
  IOMUX->SECCFG.PINCM[PB20INDEX]=0x00000081;
  IOMUX->SECCFG.PINCM[PA27INDEX]=0x00060081;
  IOMUX->SECCFG.PINCM[PA28INDEX]=0x00060081;
  GPIOA->DOE31_0|=(1<<8)|(1<<9)|(1<<16);
  GPIOB->DOE31_0|=(1<<4)|(1<<1)|(1<<20);
  GPIOA->DOE31_0&=~((1u<<27)|(1u<<28));
}
#define TogPA8()  (GPIOA->DOUTTGL31_0=(1<<8))
#define TogPB20() (GPIOB->DOUTTGL31_0=(1<<20))
static inline uint32_t BumpFL_Read(void){return(GPIOA->DIN31_0&(1u<<27))==0;}
static inline uint32_t BumpFR_Read(void){return(GPIOA->DIN31_0&(1u<<28))==0;}

void MotFwd(uint32_t d){PWMA0_Backward(d);PWMA1_Forward(d);}
void MotRev(uint32_t d){PWMA0_Forward(d);PWMA1_Backward(d);}
void MotBrk(void){PWMA0_Break();PWMA1_Break();}
void MotDiff(uint32_t dL,uint32_t dR){PWMA0_Backward(dL);PWMA1_Forward(dR);}

void DAS(void){
  uint32_t inp;static uint32_t Last;
  TogPA8();inp=ADC0_In();TogPA8();
  uint32_t now=OS_Time();FilterOutput=Filter(inp);Distance=IRDistance_Convert(FilterOutput,0);
  if(Running){FilterWork++;if(FilterWork>2){uint32_t df=OS_TimeDifference(Last,now);
    uint32_t j=(df>PERIOD)?(df-PERIOD):(PERIOD-df);if(j>MaxJitter3)MaxJitter3=j;
    if(j>=JITTERSIZE3)j=JITTERSIZE3-1;JitterHistogram3[j]++;}ChecksWork=Checks;Last=now;}
  TogPA8();
}
uint32_t Checksum,ChecksumOriginal,ChecksumErrors;
uint32_t Check(uint32_t s,uint32_t e){uint32_t sum=0;uint32_t*p=(uint32_t*)s;while((uint32_t)p<e)sum+=*p++;return sum;}
void VirusDetector(void){Checks=ChecksumErrors=0;ChecksumOriginal=Check(0,0x20000);
  while(1){TogPB20();Checksum=Check(0,0x20000);Checks++;if(Checksum!=ChecksumOriginal)ChecksumErrors++;}}
void Interpreter(void);
uint32_t Distance2;int32_t x[16],ReX[16],ImX[16];

static const char *state_name(uint8_t s){
  switch(s){case T_STRAIGHT:return "STR";case T_ENTRY:return "ENT";
    case T_APEX:return "APX";case T_EXIT:return "EXT";default:return "???";}
}
static const char *dir_name(uint8_t d){
  switch(d){case TURN_LEFT:return "L";case TURN_RIGHT:return "R";default:return "N";}
}

void Lab6(void){UART_OutString("\r\nMotor v11 (lidar-fix)");
  UART_OutString(" pol=");UART_OutUDec(POLICY_ENABLED);
  UART_OutString(" t_st=");UART_OutString((char *)state_name(g_fsm_t_st));
  UART_OutString(" J=");UART_OutUDec(MaxJitter3);
  UART_OutString("\r\n");}
void SetCarpet(void){IsCarpet=1;}
void SetFloor(void){IsCarpet=0;}

static inline int32_t Clamp(int32_t v,int32_t lo,int32_t hi){return(v<lo)?lo:(v>hi)?hi:v;}
static inline int32_t Abs(int32_t v){return(v<0)?-v:v;}

/* ============================ Motor smoothing (v8, kept) ============================ */
static int32_t smoothL=0,smoothR=0;
static uint32_t lastOutL=0,lastOutR=0;

static int32_t WheelEMA(int32_t c,int32_t t){
  int32_t diff=t-c;
  if(diff>-EMA_SNAP && diff<EMA_SNAP) return t;
  int32_t a=(t<=0)?BRAKE_ALPHA:(t<c)?DECEL_ALPHA:ACCEL_ALPHA;
  return(a*t+(256-a)*c)/256;
}
static void ApplySmoothed(int32_t tL,int32_t tR){
  smoothL=WheelEMA(smoothL,tL);smoothR=WheelEMA(smoothR,tR);
  uint32_t oL=(uint32_t)Clamp(smoothL,0,(int32_t)MOTORPERIOD);
  uint32_t oR=(uint32_t)Clamp(smoothR,0,(int32_t)MOTORPERIOD);
  if(oL==0&&oR==0){
    if(lastOutL!=0||lastOutR!=0){MotBrk();lastOutL=0;lastOutR=0;}
  }else if(oL!=lastOutL||oR!=lastOutR){
    MotDiff(oL,oR);lastOutL=oL;lastOutR=oR;
  }
}
static void HardBrake(void){smoothL=0;smoothR=0;MotBrk();lastOutL=0;lastOutR=0;}

static uint32_t lockout=0,recN=0;
static void DoRecovery(uint32_t rR,uint32_t rL,uint32_t hitFL,uint32_t hitFR){
  if(lockout>0)return;recN++;if(recN>=3)IsCarpet=1;HardBrake();
  int32_t esc=SV_CENTER;
  if(hitFL&&!hitFR)esc=SV_LEFT;else if(hitFR&&!hitFL)esc=SV_RIGHT;
  else{uint32_t hR=(rR!=0xFFFF&&rR<=2000),hL=(rL!=0xFFFF&&rL<=2000);
    if(hR&&hL)esc=(rR<rL)?SV_RIGHT:SV_LEFT;else if(hR)esc=SV_RIGHT;
    else if(hL)esc=SV_LEFT;else esc=SV_LEFT;}
  PWMG6_SetDuty((uint32_t)esc);OS_Sleep(150);
  MotRev(DBak);OS_Sleep(BACKUP_MS);HardBrake();
  PWMG6_SetDuty(SV_CENTER);OS_Sleep(BRAKE_MS);
  smoothL=0;smoothR=0;lockout=LOCKOUT_TICKS;OS_Sleep(POST_MS);
}

/* ============================ FSM STATE ============================ */
static uint8_t  s_t_st            = T_STRAIGHT;
static uint8_t  s_turn_dir        = TURN_NONE;
static uint32_t s_state_entry_ms  = 0;
static int32_t  s_smoothed_frac_q8 = 128 * 256;
static int      s_smoothed_frac_init = 0;
static int32_t  s_err_smoothed_q8 = 0;
static int32_t  s_prev_err        = 0;
static int8_t   s_prev_sensor_mode= 0;
static int32_t  s_sv_smoothed     = SV_CENTER;
static int32_t  s_cur_mot_l       = 0;
static int32_t  s_cur_mot_r       = 0;

static int32_t GetTargetFrac(uint8_t t_st, uint8_t turn_dir, float line_offset){
  int32_t frac = 128;
  if(t_st == T_ENTRY)     frac = (turn_dir == TURN_LEFT) ?  60 : 196;
  else if(t_st == T_APEX) frac = (turn_dir == TURN_LEFT) ? 196 :  60;
  else if(t_st == T_EXIT) frac = (turn_dir == TURN_LEFT) ? 100 : 156;
  frac += (int32_t)(line_offset * 96.0f);
  return Clamp(frac, 0, 256);
}

static void UpdateFSM(uint32_t runway_mm, uint8_t curv_mag, uint8_t curv_sign,
                       uint32_t now_ms, float brake_aggression){
  uint32_t in_state = now_ms - s_state_entry_ms;
  uint8_t direction = (curv_sign == 1) ? TURN_LEFT :
                       (curv_sign == 2) ? TURN_RIGHT : TURN_NONE;

  if(in_state > FSM_TIMEOUT_MS && s_t_st != T_STRAIGHT){
    s_t_st = T_STRAIGHT; s_turn_dir = TURN_NONE;
    s_state_entry_ms = now_ms; goto publish;
  }

  uint32_t entry_runway = (uint32_t)(ENTRY_RUNWAY_BASE *
                                       (1.0f + 0.5f * brake_aggression));

  if(s_t_st == T_STRAIGHT){
    if(runway_mm < entry_runway && curv_mag > ENTRY_CURV_MIN
        && direction != TURN_NONE){
      s_t_st = T_ENTRY; s_turn_dir = direction;
      s_state_entry_ms = now_ms;
    }
  } else if(s_t_st == T_ENTRY){
    if(runway_mm < APEX_RUNWAY_MAX){
      s_t_st = T_APEX; s_state_entry_ms = now_ms;
    } else if(curv_mag < (ENTRY_CURV_MIN / 2) && runway_mm > entry_runway){
      s_t_st = T_STRAIGHT; s_turn_dir = TURN_NONE;
      s_state_entry_ms = now_ms;
    }
  } else if(s_t_st == T_APEX){
    if(runway_mm > EXIT_RUNWAY_MIN && curv_mag < (EXIT_CURV_MAX * 2)){
      s_t_st = T_EXIT; s_state_entry_ms = now_ms;
    }
  } else if(s_t_st == T_EXIT){
    if(curv_mag < EXIT_CURV_MAX && runway_mm > (EXIT_RUNWAY_MIN + 300)){
      s_t_st = T_STRAIGHT; s_turn_dir = TURN_NONE;
      s_state_entry_ms = now_ms;
    } else if(curv_mag > ENTRY_CURV_MIN && direction != TURN_NONE
              && direction != s_turn_dir){
      s_t_st = T_ENTRY; s_turn_dir = direction;
      s_state_entry_ms = now_ms;
    }
  }

publish:
  g_fsm_t_st = s_t_st;
  g_fsm_turn_dir = s_turn_dir;
}

/* ============================ Velocity profile ============================ */
static uint32_t VelProfile(uint32_t fLvl, uint32_t irF,
                             uint32_t runway_mm, uint8_t curv_mag, uint8_t t_st,
                             float speed_scale, float brake_aggression,
                             float apex_speed_frac){
  if(fLvl == LV_DEAD || fLvl >= LV_ESTOP) return 0;
  if(irF != 0xFFFF && irF < IR_ESTOP_MM) return 0;

  uint32_t base;
  if(t_st == T_APEX){
    uint32_t apex_speed = (uint32_t)(D_APEX_MIN +
                                       (DCor - D_APEX_MIN) * apex_speed_frac);
    uint32_t dropoff = ((DCor - apex_speed) * curv_mag) / 255;
    base = (DCor > dropoff) ? (DCor - dropoff) : 0;
    if(base < apex_speed) base = apex_speed;
    if(base < D_APEX_MIN) base = D_APEX_MIN;
  } else if(t_st == T_ENTRY){
    uint32_t trigger = (uint32_t)(ENTRY_RUNWAY_BASE *
                                    (1.0f + 0.5f * brake_aggression));
    uint32_t eff_runway = (runway_mm < trigger) ? runway_mm : trigger;
    uint32_t brake_zone = trigger - eff_runway;
    uint32_t max_drop = DStr - D_BRAKE_MIN;
    uint32_t brake_amt = (brake_zone * curv_mag *
                           (128 + (uint32_t)(128 * brake_aggression)))
                         / (255 * 255);
    if(brake_amt > max_drop) brake_amt = max_drop;
    base = DStr - brake_amt;
  } else if(t_st == T_EXIT){
    uint32_t unwind = 255 - curv_mag;
    base = DCor + ((DStr - DCor) * unwind) / 255;
  } else {
    if(runway_mm != 0xFFFF && runway_mm < ENTRY_RUNWAY_BASE){
      uint32_t scale = (runway_mm * 256) / ENTRY_RUNWAY_BASE;
      base = DCor + ((DStr - DCor) * scale) / 256;
    } else {
      base = DStr;
    }
  }

  if(irF != 0xFFFF && irF < IR_GENTLE_MM){
    if(irF <= IR_ESTOP_MM) return 0;
    uint32_t ir_pct = ((irF - IR_ESTOP_MM) * 100) /
                       (IR_GENTLE_MM - IR_ESTOP_MM);
    base = (base * ir_pct) / 100;
  }

  base = (uint32_t)(base * speed_scale);
  if(base > MOTORPERIOD) base = MOTORPERIOD;
  return base;
}

static uint32_t ThrottleSteer(uint32_t b, int32_t sv, float apex_speed_frac){
  int32_t d = Abs(sv - SV_CENTER);
  if(d <= STEER_DEADBAND) return b;
  int32_t t = (d - STEER_DEADBAND) * 256 / ((SV_RANGE/2) - STEER_DEADBAND);
  t = Clamp(t, 0, 256);
  uint32_t dcor_scaled = (uint32_t)(DCor *
                                      (0.65f + 0.35f * apex_speed_frac));
  uint32_t corner_target = (b < dcor_scaled) ? b : dcor_scaled;
  int32_t v = (int32_t)b + (((int32_t)corner_target - (int32_t)b) * t) / 256;
  return (uint32_t)Clamp(v, 0, (int32_t)MOTORPERIOD);
}

static void TractDiff(uint32_t duty, int32_t sv, int32_t *oL, int32_t *oR){
  int32_t dS = sv - SV_CENTER, aD = Abs(dS);
  int32_t cut = Clamp(aD * (int32_t)KDf, 0, (int32_t)MDf);
  int32_t bs;
  if(duty < DStr/2) bs = 85;
  else {
    int32_t num = ((int32_t)duty - (int32_t)DStr/2) * (85-38);
    bs = 85 - num / ((int32_t)DStr/2);
    bs = Clamp(bs, 38, 85);
  }
  int32_t boost = (cut * bs) / 256;
  int32_t tL = (int32_t)duty, tR = (int32_t)duty;
  if(dS > 50){
    tL = (tL > cut) ? (tL - cut) : 0;
    tR = tR + boost;
    if(tR > MOTORPERIOD) tR = MOTORPERIOD;
  } else if(dS < -50){
    tR = (tR > cut) ? (tR - cut) : 0;
    tL = tL + boost;
    if(tL > MOTORPERIOD) tL = MOTORPERIOD;
  }
  *oL = tL; *oR = tR;
}

/* ============================ SteerAndGo ============================ */
void SteerAndGo(void){
  uint32_t recvID, recvDLC; uint8_t recvData[8];
  uint32_t fwdR=0xFFFF, fwdL=0xFFFF, irF=0xFFFF;
  uint32_t latR=0xFFFF, latL=0xFFFF;
  uint32_t rawR=0xFFFF, rawL=0xFFFF;
  uint32_t fLvl=LV_CLEAR; uint8_t sFlg=0;
  int32_t svOut;
  uint32_t bFL_cnt=0, bFR_cnt=0;
  uint32_t sensorEstopActive=0;
  uint32_t now_ms = 0;

  /* NEW in v11 — lidar state fed from CAN_LIDAR_ID (0x102) */
  uint32_t can_lidar_runway = 0xFFFF;
  uint8_t  can_lidar_curv_mag = 0;
  uint8_t  can_lidar_curv_sign = 0;
  uint32_t can_lidar_last_rx_ms = 0;
  uint32_t can_lidar_rx_count = 0;   /* for startup detection */

  PWMA0_Init(PWMUSEBUSCLK,39,MOTORPERIOD,2500,7500);PWMA0_Break();
  PWMA1_Init(PWMUSEBUSCLK,39,MOTORPERIOD,2500,7500);PWMA1_Break();
  PWMG6_Init(PWMUSEBUSCLK,39,SERVOPERIOD,SV_CENTER);

  ST7735_Message(1,0,"Wait CAN...",0);
  uint32_t canOK=0;
  while(!canOK){if(CAN_GetMailNonBlock(&recvID,&recvDLC,recvData))
    if(recvID==CAN_DIST_ID&&recvDLC>=7)canOK=1;OS_Sleep(5);}
  while(CAN_GetMailNonBlock(&recvID,&recvDLC,recvData)){}
  UART_OutString("CAN Online\r\n");

  /* Settle loop — also tracks CAN_LIDAR_ID so we know if sensor is alive */
  for(int settle=0;settle<50;settle++){
    while(CAN_GetMailNonBlock(&recvID,&recvDLC,recvData)){
      if(recvID==CAN_DIST_ID&&recvDLC>=8){
        uint16_t fR=recvData[0]|(recvData[1]<<8);
        uint16_t fL=recvData[2]|(recvData[3]<<8);
        uint16_t ir=recvData[4]|(recvData[5]<<8);
        if(fR!=0xFFFF)fwdR=fR;if(fL!=0xFFFF)fwdL=fL;
        if(ir!=0xFFFF)irF=ir;
        fLvl=recvData[6];sFlg=recvData[7];
      }else if(recvID==CAN_LAT_ID&&recvDLC>=8){
        uint16_t lR=recvData[0]|(recvData[1]<<8);
        uint16_t lL=recvData[2]|(recvData[3]<<8);
        uint16_t rR=recvData[4]|(recvData[5]<<8);
        uint16_t rL=recvData[6]|(recvData[7]<<8);
        if(lR!=0xFFFF)latR=lR;if(lL!=0xFFFF)latL=lL;
        if(rR!=0xFFFF)rawR=rR;if(rL!=0xFFFF)rawL=rL;
      }else if(recvID==CAN_LIDAR_ID&&recvDLC>=8){
        can_lidar_runway   = recvData[0]|(recvData[1]<<8);
        can_lidar_curv_mag = recvData[2];
        can_lidar_curv_sign= recvData[3];
        can_lidar_last_rx_ms = (uint32_t)(settle * CTRL_MS);
        can_lidar_rx_count++;
      }
    }
    ST7735_Message(1,0,"Settling...",50-settle);
    OS_Sleep(CTRL_MS);
  }
  if(can_lidar_rx_count > 0){
    UART_OutString("Lidar CAN OK (");
    UART_OutUDec(can_lidar_rx_count);
    UART_OutString(" pkts)\r\n");
  } else {
    UART_OutString("WARN: NO lidar CAN 0x102 received. Check sensor board.\r\n");
  }
  ST7735_Message(1,0,"GO!        ",0);
  s_state_entry_ms = 0;
  now_ms = 50 * CTRL_MS;   /* continue timekeeping from settle */

  while(1){
    if(lockout>0) lockout--;
    now_ms += CTRL_MS;

    /* 1. CAN receive — now includes CAN_LIDAR_ID (0x102) */
    sensorEstopActive=0;
    while(CAN_GetMailNonBlock(&recvID,&recvDLC,recvData)){
      if(recvID==CAN_DIST_ID&&recvDLC>=8){
        uint16_t fR=recvData[0]|(recvData[1]<<8);
        uint16_t fL=recvData[2]|(recvData[3]<<8);
        uint16_t ir=recvData[4]|(recvData[5]<<8);
        if(fR!=0xFFFF)fwdR=fR;if(fL!=0xFFFF)fwdL=fL;
        if(ir!=0xFFFF)irF=ir;
        fLvl=recvData[6];sFlg=recvData[7];
      }else if(recvID==CAN_LAT_ID&&recvDLC>=8){
        uint16_t lR=recvData[0]|(recvData[1]<<8);
        uint16_t lL=recvData[2]|(recvData[3]<<8);
        uint16_t rR=recvData[4]|(recvData[5]<<8);
        uint16_t rL=recvData[6]|(recvData[7]<<8);
        if(lR!=0xFFFF)latR=lR;if(lL!=0xFFFF)latL=lL;
        if(rR!=0xFFFF)rawR=rR;if(rL!=0xFFFF)rawL=rL;
      }else if(recvID==CAN_LIDAR_ID&&recvDLC>=8){
        /* NEW in v11 — this was the bug in v10. */
        can_lidar_runway   = recvData[0]|(recvData[1]<<8);
        can_lidar_curv_mag = recvData[2];
        can_lidar_curv_sign= recvData[3];
        /* bytes 4-7 are LidarLeft/LidarRight — not consumed by FSM currently
         * but useful for telemetry; ignore to save cycles. */
        can_lidar_last_rx_ms = now_ms;
      }else if(recvID==CAN_ESTOP_ID){
        if(recvData[0]!=0) sensorEstopActive=1;
      }
    }

    /* 2. Lidar validity: timeout if stale */
    uint32_t lidar_age_ms = (can_lidar_last_rx_ms > 0) ?
                             (now_ms - can_lidar_last_rx_ms) : 0xFFFFFFFF;
    uint8_t lidar_valid = (can_lidar_last_rx_ms > 0)
                           && (lidar_age_ms < LIDAR_TIMEOUT_MS);

    /* 3. Select runway/curvature source */
    uint32_t runway_mm;
    uint8_t  curv_mag, curv_sign;
    if(lidar_valid){
      runway_mm = can_lidar_runway;
      curv_mag  = can_lidar_curv_mag;
      curv_sign = can_lidar_curv_sign;
    } else {
      /* No lidar → FSM holds T_STRAIGHT (no corner), limp mode caps speed below. */
      runway_mm = 0xFFFF;
      curv_mag  = 0;
      curv_sign = 0;
    }

    /* 4. Publish sensor globals for policy_inference.c (consistent w/ sim) */
    g_luna_r_raw_mm   = (uint16_t)rawR;
    g_luna_l_raw_mm   = (uint16_t)rawL;
    g_ir_front_mm     = (uint16_t)irF;
    g_lidar_runway_mm = (uint16_t)runway_mm;
    g_lidar_curv_mag  = curv_mag;
    g_lidar_curv_sign = curv_sign;

    /* 5. Bumps */
    if(BumpFL_Read()) bFL_cnt++; else bFL_cnt=0;
    if(BumpFR_Read()) bFR_cnt++; else bFR_cnt=0;
    uint32_t bC=0, hitFL=0, hitFR=0;
    if(bFL_cnt>=BUMP_DEBOUNCE){bC=1;hitFL=1;bFL_cnt=0;}
    if(bFR_cnt>=BUMP_DEBOUNCE){bC=1;hitFR=1;bFR_cnt=0;}
    g_bump_fl = hitFL; g_bump_fr = hitFR;

    /* 6. Recovery */
    if(bC && lockout==0){
      DoRecovery(rawR,rawL,hitFL,hitFR);
      s_prev_err = 0; s_err_smoothed_q8 = 0;
      s_sv_smoothed = SV_CENTER;
      s_t_st = T_STRAIGHT; s_turn_dir = TURN_NONE;
      s_state_entry_ms = now_ms;
      OS_Sleep(CTRL_MS); continue;
    }

    /* 7. Sensor e-stop */
    if(sensorEstopActive || fLvl==LV_DEAD){
      ApplySmoothed(0,0);
      {static uint32_t hDiv=0;
        if(++hDiv>=10){hDiv=0;ST7735_Message(1,0,"HOLD       ",fLvl);}}
      OS_Sleep(CTRL_MS); continue;
    }

    /* 8. Luna lateral projection */
    uint32_t sLatR = 0xFFFF, sLatL = 0xFFFF;
    if(rawR != 0xFFFF) sLatR = (uint32_t)(((uint64_t)rawR * LN_LAT_Q10) >> 10);
    if(rawL != 0xFFFF) sLatL = (uint32_t)(((uint64_t)rawL * LN_LAT_Q10) >> 10);
    uint32_t hR = (sFlg & F_RV) && rawR != 0xFFFF && sLatR <= 1500;
    uint32_t hL = (sFlg & F_LV) && rawL != 0xFFFF && sLatL <= 1500;

    /* 9. Read PolicyMods */
    PolicyMods pm;
    #if POLICY_ENABLED
      pm = g_policy_mods;
    #else
      PolicyInference_GetDefaults(&pm);
    #endif

    /* 10. FSM transitions (now using REAL lidar data when valid) */
    UpdateFSM(runway_mm, curv_mag, curv_sign, now_ms, pm.brake_aggression);

    /* 11. Target fraction (smoothed) */
    int32_t raw_frac = GetTargetFrac(s_t_st, s_turn_dir, pm.line_offset);
    if(!s_smoothed_frac_init){
      s_smoothed_frac_q8 = raw_frac * 256;
      s_smoothed_frac_init = 1;
    } else {
      s_smoothed_frac_q8 = (FRAC_ALPHA * raw_frac * 256 +
                             (256 - FRAC_ALPHA) * s_smoothed_frac_q8) / 256;
    }
    int32_t smoothed_frac = s_smoothed_frac_q8 / 256;

    /* 12. Path error based on sensor-validity mode */
    int8_t mode = (hR && hL) ? 2 : hR ? 1 : hL ? -1 : 0;
    int32_t raw_err = 0;
    if(mode == 2){
      int32_t corridor = (int32_t)sLatR + (int32_t)sLatL;
      int32_t tgt_r = (corridor * smoothed_frac) / 256;
      tgt_r = Clamp(tgt_r, MIN_WALL_CLEARANCE_MM,
                     corridor - MIN_WALL_CLEARANCE_MM);
      raw_err = (int32_t)sLatR - tgt_r;
    } else if(mode == 1){
      int32_t tgt_r = (NOMINAL_CORRIDOR * smoothed_frac) / 256;
      tgt_r = Clamp(tgt_r, MIN_WALL_CLEARANCE_MM,
                     NOMINAL_CORRIDOR - MIN_WALL_CLEARANCE_MM);
      raw_err = (int32_t)sLatR - tgt_r;
    } else if(mode == -1){
      int32_t tgt_l = (NOMINAL_CORRIDOR * (256 - smoothed_frac)) / 256;
      tgt_l = Clamp(tgt_l, MIN_WALL_CLEARANCE_MM,
                     NOMINAL_CORRIDOR - MIN_WALL_CLEARANCE_MM);
      raw_err = tgt_l - (int32_t)sLatL;
    }

    if(mode != s_prev_sensor_mode){
      s_err_smoothed_q8 = raw_err * 256;
      s_prev_err = raw_err;
    }
    s_prev_sensor_mode = mode;

    /* 13. LPF + deriv clamp */
    s_err_smoothed_q8 = (ERR_LPF_ALPHA * raw_err * 256 +
                          (256 - ERR_LPF_ALPHA) * s_err_smoothed_q8) / 256;
    int32_t err = s_err_smoothed_q8 / 256;
    int32_t raw_deriv = err - s_prev_err;
    int32_t deriv = Clamp(raw_deriv, -DERIV_CLAMP_MM, DERIV_CLAMP_MM);
    s_prev_err = err;

    /* 14. PD with speed-scheduled gains */
    int32_t duty_avg = (smoothL + smoothR) / 2;
    int32_t speed_q8 = (duty_avg * 256) / MOTORPERIOD;
    int32_t kp_scale_256 = 256 - (45 * speed_q8) / 100;
    int32_t kd_scale_256 = 256 + (40 * speed_q8) / 100;
    int32_t kp_eff = (KP_WALL * kp_scale_256) >> 8;
    int32_t kd_eff = (KD_WALL * kd_scale_256) >> 8;
    int32_t pid = (kp_eff * err + kd_eff * deriv) >> PID_SH;

    /* 15. Obstacle FF + apex corner FF */
    int32_t obst_ff = 0;
    if(fwdR!=0xFFFF && fwdR<=3000 && fwdL!=0xFFFF && fwdL<=3000){
      int32_t div = (int32_t)fwdR - (int32_t)fwdL;
      uint32_t fm = (fwdR < fwdL) ? fwdR : fwdL;
      if(fm < 400 && Abs(div) > 150){
        obst_ff = Clamp(div / 2, -250, 250);
      }
    } else if(fwdR!=0xFFFF && fwdR<=3000 && (fwdL==0xFFFF || fwdL>3000)){
      if(fwdR < 300) obst_ff = -Clamp((300 - (int32_t)fwdR)/2, 0, 200);
    } else if(fwdL!=0xFFFF && fwdL<=3000 && (fwdR==0xFFFF || fwdR>3000)){
      if(fwdL < 300) obst_ff = Clamp((300 - (int32_t)fwdL)/2, 0, 200);
    }
    int32_t ff = obst_ff;
    if(s_t_st == T_APEX && fwdR!=0xFFFF && fwdR<=3000
        && fwdL!=0xFFFF && fwdL<=3000){
      ff += Clamp((((int32_t)fwdR - (int32_t)fwdL) * KFF) >> 3,
                   -FF_MAX, FF_MAX);
    }

    /* 16. Steer bias + servo smoothing */
    int32_t rl_bias_units = (int32_t)(pm.steer_bias * 600.0f);
    int32_t tgt = Clamp(SV_CENTER - pid - ff - rl_bias_units,
                          SV_LEFT, SV_RIGHT);
    int32_t sv_alpha = (s_t_st == T_STRAIGHT) ?
                        SV_ALPHA_STRAIGHT : SV_ALPHA_CORNER;
    s_sv_smoothed = (sv_alpha * tgt +
                      (256 - sv_alpha) * s_sv_smoothed) / 256;
    svOut = Clamp(s_sv_smoothed, SV_LEFT, SV_RIGHT);
    PWMG6_SetDuty((uint32_t)svOut);

    /* 17. Velocity */
    uint32_t base_duty = VelProfile(fLvl, irF, runway_mm, curv_mag, s_t_st,
                                      pm.speed_scale, pm.brake_aggression,
                                      pm.apex_speed_frac);

    /* NEW in v11 — limp mode: cap duty if lidar is stale/missing */
    if(!lidar_valid){
      uint32_t limp_cap = (DStr * LIMP_DUTY_FRAC) / 100;
      if(base_duty > limp_cap) base_duty = limp_cap;
    }

    if(base_duty == 0){
      s_cur_mot_l = (s_cur_mot_l > MAX_DECEL) ? s_cur_mot_l - MAX_DECEL : 0;
      s_cur_mot_r = (s_cur_mot_r > MAX_DECEL) ? s_cur_mot_r - MAX_DECEL : 0;
      ApplySmoothed(s_cur_mot_l, s_cur_mot_r);
    } else {
      uint32_t coupled = ThrottleSteer(base_duty, svOut, pm.apex_speed_frac);
      int32_t tL, tR;
      TractDiff(coupled, svOut, &tL, &tR);

      #define SLEW(cur, t) (((cur) < (t)) ? \
        (((t) < (cur) + MAX_ACCEL) ? (t) : (cur) + MAX_ACCEL) : \
        (((t) > (cur) - MAX_DECEL) ? (t) : (cur) - MAX_DECEL))
      s_cur_mot_l = SLEW(s_cur_mot_l, tL);
      s_cur_mot_r = SLEW(s_cur_mot_r, tR);
      s_cur_mot_l = Clamp(s_cur_mot_l, 0, MOTORPERIOD);
      s_cur_mot_r = Clamp(s_cur_mot_r, 0, MOTORPERIOD);
      ApplySmoothed(s_cur_mot_l, s_cur_mot_r);
    }

    /* 18. LCD (5 Hz) */
    {static uint32_t lcdDiv=0;
      if(++lcdDiv>=10){lcdDiv=0;
        ST7735_Message(1,0,(char*)state_name(s_t_st),s_turn_dir);
        ST7735_Message(1,1,"err=",err);
        ST7735_Message(1,2,"sv=",svOut);
        ST7735_Message(1,3,"duty=",(s_cur_mot_l + s_cur_mot_r)/2);
    }}

    /* 19. NEW in v11 — UART diagnostic dump @ 2 Hz */
    {static uint32_t uDiv=0;
      if(++uDiv>=25){uDiv=0;
        UART_OutString("[");
        UART_OutString((char*)state_name(s_t_st));
        UART_OutString(" ");
        UART_OutString((char*)dir_name(s_turn_dir));
        UART_OutString(" run=");UART_OutUDec(runway_mm==0xFFFF?9999:runway_mm);
        UART_OutString(" crv=");UART_OutUDec(curv_mag);
        UART_OutString("/");UART_OutUDec(curv_sign);
        UART_OutString(" md=");UART_OutSDec((int32_t)mode);
        UART_OutString(" R=");UART_OutUDec(sLatR==0xFFFF?9999:sLatR);
        UART_OutString(" L=");UART_OutUDec(sLatL==0xFFFF?9999:sLatL);
        UART_OutString(" e=");UART_OutSDec(err);
        UART_OutString(" sv=");UART_OutUDec((uint32_t)svOut);
        UART_OutString(" d=");UART_OutUDec((uint32_t)((s_cur_mot_l+s_cur_mot_r)/2));
        UART_OutString(" lid=");UART_OutUDec(lidar_valid);
        UART_OutString("]\r\n");
    }}

    OS_Sleep(CTRL_MS);
  }
}

void PolicyInferenceTask(void){
  PolicyInference_Init();
  OS_Sleep(500);
  while(1){
    PolicyInference_Step();
    OS_Sleep(POLICY_MS);
  }
}

char *robot_name="R9";
extern uint32_t SysTickElapsed;
const char Embedded_ece[]="embedded.ece.utexas.edu";
uint32_t AddThreadStart,AddThreadElapsed;
void Send_Telemetry(void){
  static char msg[256];char Status[16];
  snprintf(msg,256,"GET /php/json/write.php?name=%s&bump=%u&steering=0&right=0&left=0&systick=%u&addthread=%u&jitter=%u HTTP/1.0\r\nHOST: embedded.ece.utexas.edu\r\n\r\n",
    robot_name,0u,SysTickElapsed,AddThreadElapsed,MaxJitter3);
  if(ESP8266_MakeTCPConnection((char*)Embedded_ece,80,0,false)){
    ESP8266_StartReceiveSearch("status=");
    if(ESP8266_Send(msg)){uint32_t to=1000;char*s;
      do{s=ESP8266_GetReceiveBuffer();if(!s)OS_Sleep(5);to--;}while(!s&&to>0);
      if(s){int i=0;while(*s!=' '&&*s!='\r'&&*s!='\n'&&i<15){Status[i++]=*s++;}Status[i]=0;
        UART_OutString("Status:");UART_OutString(Status);UART_OutString("\r\n");}}
    ESP8266_CloseTCPConnection();}
}
void Telemetry(void){if(!ESP8266_Init(true,false)){OS_Kill();}ESP8266_GetVersionNumber();
  if(!ESP8266_Connect(true)){OS_Kill();}UART_OutString("\r\nWi-Fi up\r\n");
  while(1){Send_Telemetry();OS_Sleep(5000);}}

int realmain(void){
  OS_Init();Logic_Init();DataLost=0;FilterWork=0;Jitter3_Init();Running=1;
  OS_MailBox_Init();OS_Fifo_Init(256);ADC0_Init(3,ADCVREF_VDDA);
  OS_InitSemaphore(&LCDFree,1);
  OS_AddPeriodicThread(&DAS,TIME_1MS,0);
  OS_AddPeriodicThread(&disk_timerproc,TIME_1MS,1);
  NumCreated=0;
  NumCreated+=OS_AddThread(&SteerAndGo,128,0);
  #if POLICY_ENABLED
    NumCreated+=OS_AddThread(&PolicyInferenceTask,256,2);
  #endif
  NumCreated+=OS_AddThread(&Interpreter,128,1);
  NumCreated+=OS_AddThread(&VirusDetector,128,3);
  CAN_Init();CAN_EnableInterrupts(1);
  OS_Launch(TIME_2MS);
  return 0;
}
int main(void){
  __disable_irq();Clock_Init80MHz(0);LaunchPad_Init();
  ST7735_InitR(INITR_BLACKTAB);ST7735_FillScreen(ST7735_BLACK);
  ST7735_SetCursor(0,0);UART_Init(1);
  IOMUX->SECCFG.PINCM[PA27INDEX]=0x00060081;
  IOMUX->SECCFG.PINCM[PA28INDEX]=0x00060081;
  GPIOA->DOE31_0&=~((1u<<27)|(1u<<28));
  UART_OutString("\r\n--- Motor v11 (lidar-fix, POLICY=");
  UART_OutUDec(POLICY_ENABLED);UART_OutString(") Boot ---\r\n");
  realmain();
}