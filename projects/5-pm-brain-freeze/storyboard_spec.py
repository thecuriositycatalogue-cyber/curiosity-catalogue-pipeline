#!/usr/bin/env python3
"""US-localized 4-act script & storyboard specification for 'The 5 PM Brain Freeze Explained'."""

from __future__ import annotations

import json
import re
from pathlib import Path

PROJECT_DIR = Path.home() / "youtube-channel/projects/5-pm-brain-freeze"

# Each entry represents one complete spoken sentence paired with 1 or 2 visual beats.
# Format:
#   (act, stage, sfx, text, [(pose, framing, prop_type, label), ...])
# When 2 visual tuples are given, the sentence's measured audio duration is split evenly across two distinct SVG scenes (~2.7-3.4s each).
SENTENCES = [
    # =========================================================================
    # ACT 1: THE 5 PM PARADOX & MOOD-REPAIR HIJACK (~0:00 - 3:00)
    # =========================================================================
    (1, "stage_white_grey", "thud",
     "You blame willpower at 5 PM, yet lose 25 minutes staring at one tiny email.",
     [("stressed", "closeup", "clock_5pm", "5:00 PM"), ("stressed", "left", "tiny_email", "TINY EMAIL"), ("shocked", "right", "lost_25m", "25 MIN LOST")]),

    (1, "stage_sky", "whoosh",
     "You drove 30 miles through interstate traffic and crushed four hours of meetings.",
     [("neutral", "wide", "highway_commute", "30 MILES"), ("pointing", "right", "meeting_stack", "4 HRS WORK")]),

    (1, "stage_white_grey", "scratch",
     "Yet one two-minute task at five makes your brain freeze like a brick wall.",
     [("shocked", "closeup", "laptop_inbox", "2 MIN TASK"), ("stressed", "center", "brain_lock", "BRICK WALL")]),

    (1, "stage_space_navy", "ding",
     "It is not laziness—a hidden neural tug-of-war flips on your threat alarm, and breaking it takes under sixty seconds.",
     [("curious", "center", "threat_scale", "NOT LAZINESS"), ("pointing", "left", "brain_wire", "NEURAL TRAP"), ("celebrating", "right", "stopwatch_60s", "60s RESET")]),

    (1, "stage_space_navy", "thud",
     "Here is the strange circuit locking your focus down—and the exact switch that resets it fast.",
     [("pointing", "left", "amygdala_alarm", "THE CIRCUIT"), ("thinking", "right", "key_lock", "THE SWITCH")]),

    # --- Everyday American Workday Mirror (0:35 - 1:40) ---
    (1, "stage_white_tan", "whoosh",
     "Picture a standard Tuesday afternoon anywhere in America: it is 4:52 PM and your coffee went cold.",
     [("stressed", "left", "cold_coffee", "4:52 PM"), ("neutral", "right", "office_desk", "COLD COFFEE")]),

    (1, "stage_white_tan", "typewriter_tick",
     "Slack has been chirping since 9 AM, your inbox holds a hundred unread threads, and your shoulders hurt.",
     [("stressed", "left", "slack_pings", "PING! PING!"), ("stressed", "center", "inbox_100", "100+ UNREAD"), ("stressed", "right", "shoulder_ache", "9 AM - 5 PM")]),

    (1, "stage_white_grey", "pop",
     "All that stands between you and closing your laptop is one small expense form or a two-line reply.",
     [("neutral", "center", "tiny_form", "$0 FORM"), ("pointing", "right", "two_line_reply", "2 LINES")]),

    (1, "stage_sky", "typewriter_tick",
     "By any logical measure, knocking it out takes a hundred and twenty seconds—less time than waiting at a drive-thru.",
     [("curious", "left", "stopwatch_2m", "120 SEC"), ("pointing", "right", "drive_thru", "DRIVE-THRU")]),

    (1, "stage_white_grey", "pop",
     "You do not even need special expertise or extra software; you already know every word you need to type.",
     [("thinking", "left", "keyboard_ready", "EASY TYPE"), ("neutral", "right", "simple_draft", "NO SKILL GAP")]),

    (1, "stage_white_grey", "scratch",
     "Instead, you open another browser tab, pick up your phone, and somehow burn forty-five minutes avoiding it.",
     [("stressed", "left", "browser_tabs", "NEW TAB"), ("stressed", "closeup", "scroll_phone", "45 MIN GONE"), ("shocked", "right", "clock_537", "5:37 PM")]),

    (1, "stage_white_grey", "pop",
     "Even worse, you drive home thinking about that tiny unfinished task all through dinner and into bedtime.",
     [("stressed", "wide", "evening_drive", "STUCK IN HEAD"), ("stressed", "center", "guilt_cloud", "GUILT LOOP")]),

    (1, "stage_white_grey", "ding",
     "If avoiding the task feels worse than doing it, why on earth does your brain keep hitting pause?",
     [("curious", "center", "avoid_vs_do", "MAKES NO SENSE"), ("thinking", "right", "pause_button", "WHY PAUSE?")]),

    # --- Pattern Interrupt: Mood Repair Theory (1:40 - 2:55) ---
    (1, "stage_space_navy", "whoosh",
     "For decades, people assumed procrastination was a time-management flaw—until behavioral researchers proved that idea backward.",
     [("pointing", "left", "calendar_cross", "NOT TIME"), ("curious", "right", "study_card", "PROVED WRONG")]),

    (1, "stage_space_navy", "ding",
     "Procrastination researchers Dr. Timothy Pychyl and Dr. Fuschia Sirois found that avoidance has almost nothing to do with calendars.",
     [("curious", "left", "researcher_duo", "PYCHYL & SIROIS"), ("pointing", "right", "planner_x", "NOT PLANNERS"), ("thinking", "center", "calendar_cross", "NOT CALENDARS")]),

    (1, "stage_space_navy", "thud",
     "Instead, it is an emotion-regulation trap: your brain flags boring, vague, or mildly annoying chores as immediate threats.",
     [("shocked", "center", "amygdala_alarm", "THREAT SIGNAL"), ("stressed", "right", "mood_trap", "MOOD TRAP"), ("pointing", "left", "vague_chore", "BORING CHORE")]),

    (1, "stage_white_grey", "pop",
     "Inside your skull, two systems collide: your rational prefrontal cortex wants the form finished before dinner tonight.",
     [("thinking", "left", "pfc_blueprint", "PREFRONTAL"), ("pointing", "right", "dinner_goal", "LONG-TERM")]),

    (1, "stage_white_grey", "scratch",
     "Meanwhile, your ancient amygdala cares about only one thing: shutting down uncomfortable feelings right this second.",
     [("shocked", "center", "amygdala_vs_pfc", "HIJACKED"), ("stressed", "closeup", "red_override", "OVERRIDE")]),

    (1, "stage_white_grey", "pop",
     "Every tiny annoyance—remembering a password, checking a receipt, wording a polite email—feels like mild friction.",
     [("stressed", "left", "password_box", "PASSWORD?"), ("stressed", "center", "receipt_pile", "RECEIPTS"), ("stressed", "right", "cursor_blink", "FRICTION")]),

    (1, "stage_white_grey", "ding",
     "The split second you click away to a funny video or your phone, your brain gets an instant hit of relief.",
     [("celebrating", "left", "relief_pill", "INSTANT RELIEF"), ("curious", "right", "escape_door", "MOOD REPAIR")]),

    # --- Negative Reinforcement & Act 1->2 Re-Hook (2:55 - 3:45) ---
    (1, "stage_white_tan", "whoosh",
     "Psychologists call that short-term mood repair, and it teaches your nervous system a dangerous habit loop.",
     [("pointing", "left", "habit_loop_circle", "TRAP LOOP"), ("thinking", "right", "cue_avoid_relief", "REINFORCED")]),

    (1, "stage_white_tan", "typewriter_tick",
     "Because running away felt soothing, your brain learns that avoidance equals safety—so tomorrow at five it fires twice as fast.",
     [("stressed", "left", "alarm_grow", "AVOID = SAFE"), ("shocked", "right", "spiral_down", "NEXT DAY"), ("stressed", "closeup", "alarm_2x", "2X LOUDER")]),

    (1, "stage_white_tan", "pop",
     "Every skipped two-minute chore quietly strengthens that escape pathway until opening your inbox triggers instant dread.",
     [("stressed", "center", "deep_groove", "STRONGER HABIT"), ("shocked", "left", "dread_screen", "INSTANT DREAD")]),

    (1, "stage_space_navy", "ding",
     "Wait—that explains why your brain ducks discomfort, yet it creates an even stranger contradiction.",
     [("curious", "center", "scale_paradox", "WAIT A SECOND"), ("thinking", "left", "two_mysteries", "PARADOX")]),

    (1, "stage_space_navy", "thud",
     "If your brain avoids discomfort to protect your mood, why can you crush an intense workplace crisis—yet freeze on one tiny email?",
     [("pointing", "closeup", "crisis_vs_email", "CRISIS VS EMAIL"), ("shocked", "center", "question_bolt", "WHY THIS?"), ("curious", "left", "tiny_email", "TINY EMAIL")]),

    # =========================================================================
    # ACT 2: THE DOPAMINE PREDICTION TRAP (~3:05 - 6:00)
    # =========================================================================
    (2, "stage_space_navy", "whoosh",
     "To crack that paradox, we have to erase the biggest pop-science myth about the molecule called dopamine.",
     [("thinking", "left", "brain_wire", "DOPAMINE"), ("pointing", "right", "myth_busted", "MYTH BUSTED")]),

    (2, "stage_space_navy", "pop",
     "Most people assume dopamine is a simple pleasure chemical—the cozy reward you feel after crossing the finish line.",
     [("neutral", "left", "cross_pleasure", "NOT PLEASURE"), ("curious", "right", "finish_trophy", "FINISH LINE"), ("thinking", "center", "dopamine_myth", "COZY MYTH")]),

    (2, "stage_space_navy", "ding",
     "In the 1990s, neuroscientist Wolfram Schultz recorded midbrain dopamine neurons and uncovered something far sharper.",
     [("curious", "center", "schultz_graph", "WOLFRAM SCHULTZ"), ("thinking", "left", "neuron_probe", "1990S STUDY"), ("pointing", "right", "brain_wire", "MIDBRAIN")]),

    (2, "stage_white_tan", "pop",
     "In his conditioning experiments, a simple sensory cue—like a light or sound—predicted a drop of sweet juice.",
     [("pointing", "left", "bell_juice", "CUE -> REWARD"), ("curious", "right", "juice_drop", "EXPECTED")]),

    (2, "stage_white_tan", "ding",
     "Once the brain learned that link, dopamine stopped spiking at the reward itself and jumped forward to the cue.",
     [("celebrating", "left", "spike_at_cue", "SPIKE AT CUE"), ("pointing", "right", "prediction_arrow", "ANTICIPATION")]),

    (2, "stage_space_navy", "scratch",
     "And when an expected reward stayed completely routine with zero surprise, dopamine stayed flat—or dipped below baseline.",
     [("shocked", "right", "flat_line_dip", "ZERO SURPRISE"), ("stressed", "center", "baseline_dip", "BELOW BASE"), ("thinking", "left", "flat_chart", "FLAT LINE")]),

    (2, "stage_white_grey", "whoosh",
     "Schultz proved dopamine is a reward-prediction error signal: it tracks the gap between effort and unexpected upside.",
     [("curious", "center", "rpe_formula", "EXPECTED VS REAL"), ("pointing", "left", "gap_meter", "PREDICTION GAP"), ("celebrating", "right", "upside_star", "SURPRISE GAP")]),

    # --- Why Big Crises Beat Tiny Tasks (4:05 - 5:05) ---
    (2, "stage_white_grey", "pop",
     "Now apply that prediction math to a chaotic afternoon at a US office or home desk.",
     [("pointing", "left", "office_map", "WORKDAY MATH"), ("thinking", "right", "brain_calculator", "COST / REWARD")]),

    (2, "stage_white_grey", "celebrating",
     "During a major client crisis, the stakes are unmistakable: solving it brings immediate relief, team praise, and a clear win.",
     [("pointing", "left", "crisis_hero", "HIGH STAKES"), ("celebrating", "right", "trophy_payoff", "CLEAR WIN"), ("pointing", "center", "team_applause", "VISIBLE WIN")]),

    (2, "stage_white_grey", "pop",
     "Because the threat is huge and the payoff is obvious, your brain floods the circuit with focus and urgency.",
     [("pointing", "left", "urgency_bolt", "HIGH URGENCY"), ("celebrating", "right", "laser_focus", "LOCKED IN")]),

    (2, "stage_white_tan", "whoosh",
     "Now compare that to submitting a routine mileage form or answering a lukewarm vendor email at 5:04 PM.",
     [("stressed", "center", "flat_chore_box", "ZERO UPSIDE"), ("neutral", "left", "mileage_form", "5:04 PM CHORE")]),

    (2, "stage_white_tan", "typewriter_tick",
     "Nobody cheers when you finish it, the payoff feels invisible, and the minor hassle hits you immediately.",
     [("thinking", "left", "reward_scale_zero", "NO APPLAUSE"), ("stressed", "right", "zero_spark", "NO DOPAMINE")]),

    (2, "stage_white_tan", "thud",
     "Your midbrain runs cold math in half a second: effort upfront, zero surprise upside—initiate full resistance.",
     [("stressed", "right", "cost_vs_reward", "NEGATIVE MATH"), ("shocked", "closeup", "resistance_wall", "SHUTDOWN")]),

    (2, "stage_space_navy", "scratch",
     "And in modern American life, there is a second amplifier quietly making that dopamine math ten times worse.",
     [("curious", "closeup", "phone_contrast", "BASELINE SHIFT"), ("shocked", "center", "ten_x_amp", "10X WORSE")]),

    # --- High-Stimulation Contrast & Act 2->3 Re-Hook (5:05 - 6:15) ---
    (2, "stage_space_navy", "whoosh",
     "Sitting six inches from your keyboard is a glowing rectangle engineered around unpredictable, high-contrast dopamine spikes.",
     [("shocked", "left", "slot_feed", "6 INCHES AWAY"), ("stressed", "right", "glow_phone", "VARIABLE REWARD")]),

    (2, "stage_space_navy", "pop",
     "Every swipe serves novelty, outrage, or a funny clip—like standing next to a 100-degree heater before walking into a 65-degree room.",
     [("stressed", "right", "spike_vs_flat", "100F VS 65F"), ("shocked", "left", "thermometer_drop", "CONTRAST SHOCK"), ("stressed", "center", "heater_to_ac", "TEMPERATURE DROP")]),

    (2, "stage_white_grey", "typewriter_tick",
     "The 65-degree room did not actually turn icy, yet your skin reads it as freezing cold by sheer contrast.",
     [("stressed", "center", "cold_room", "FELT COLDER"), ("thinking", "right", "perception_trick", "CONTRAST")]),

    (2, "stage_white_grey", "ding",
     "After a day of fast digital feeds, a quiet black-and-white spreadsheet looks painfully dull to your reward system.",
     [("pointing", "left", "inbox_contrast", "DULL SCREEN"), ("stressed", "right", "spreadsheet_yawn", "LOW CONTRAST")]),

    (2, "stage_white_grey", "pop",
     "Even a two-minute chore feels heavy when your nervous system was just calibrating itself against thirty-second video loops.",
     [("stressed", "left", "feed_calibration", "HIGH BASELINE"), ("thinking", "right", "tiny_vs_heavy", "FEELS HEAVY")]),

    (2, "stage_white_grey", "whoosh",
     "Still, that leaves one stubborn mystery: both your phone and your inbox exist at nine in the morning too.",
     [("curious", "center", "clock_9am_5pm", "9 AM VS 5 PM"), ("thinking", "left", "same_desk", "SAME TOOLS")]),

    (2, "stage_space_navy", "thud",
     "Why can you knock out that exact two-minute chore effortlessly at 9 AM, yet hit a mental brick wall at 5 PM?",
     [("pointing", "closeup", "heavy_weight", "WHY 5 PM?"), ("shocked", "center", "wall_5pm", "9 AM != 5 PM"), ("curious", "left", "brick_wall", "BRICK WALL")]),

    # =========================================================================
    # ACT 3: ATTENTION RESIDUE & THE 47-SECOND FRACTURE (~6:00 - 9:05)
    # =========================================================================
    (3, "stage_white_grey", "whoosh",
     "That time-of-day collapse is where Dr. Gloria Mark's research at the University of California, Irvine hits uncomfortably close to home.",
     [("curious", "left", "uci_study", "GLORIA MARK"), ("pointing", "right", "field_study", "UC IRVINE"), ("thinking", "center", "office_desk", "REAL WORK")]),

    (3, "stage_white_grey", "pop",
     "For two decades, Mark tracked real American knowledge workers in live workplaces instead of sterile laboratory tests.",
     [("pointing", "right", "screen_drop", "20 YEARS"), ("thinking", "left", "worker_tracker", "LIVE WORK")]),

    (3, "stage_white_grey", "thud",
     "Back in 2004, people kept attention on one screen for about two and a half minutes—in recent years it dropped to 47 seconds.",
     [("shocked", "center", "timer_47s", "150s -> 47s"), ("stressed", "closeup", "stopwatch_47", "47 SECONDS"), ("pointing", "right", "attention_drop", "3X SHORTER")]),

    (3, "stage_white_tan", "typewriter_tick",
     "Even more surprising, workers were not only derailed by coworkers—they interrupted themselves roughly as often as external alerts.",
     [("stressed", "left", "self_interrupt", "SELF-SWITCH"), ("shocked", "right", "ping_self", "OWN HABIT"), ("stressed", "center", "browser_tabs", "TAB HOP")]),

    (3, "stage_white_tan", "scratch",
     "And her field data exposed a brutal recovery tax: getting back on track after an interruption averages 25 minutes and 15 seconds.",
     [("shocked", "right", "timer_25m", "25 MIN 15 SEC"), ("stressed", "center", "recovery_bar", "RECOVERY TAX"), ("stressed", "left", "lost_focus_bar", "DETOUR")]),

    (3, "stage_white_tan", "pop",
     "In her email studies, more daily time spent inside an inbox tracked directly with higher stress and lower perceived productivity.",
     [("stressed", "center", "email_stress", "INBOX STRESS"), ("pointing", "left", "stress_graph", "LOWER OUTPUT")]),

    (3, "stage_white_grey", "ding",
     "Now stretch that fractured 47-second rhythm across eight hours of Slack pings, calendar invites, and half-finished tabs.",
     [("stressed", "left", "eight_hour_grind", "8 HOURS"), ("stressed", "right", "fractured_bars", "FRAGMENTED")]),

    # --- Sophie Leroy: Attention Residue & Full Working RAM (7:15 - 8:40) ---
    (3, "stage_space_navy", "whoosh",
     "By 5 PM, you are not simply tired—your working memory is jammed with invisible leftover code.",
     [("thinking", "left", "ram_bars", "MENTAL RAM"), ("stressed", "right", "leftover_code", "JAMMED")]),

    (3, "stage_space_navy", "ding",
     "Organizational psychologist Dr. Sophie Leroy gave that invisible lag a name in her 2009 study: attention residue.",
     [("pointing", "right", "leroy_study", "SOPHIE LEROY"), ("curious", "center", "residue_badge", "ATTENTION RESIDUE")]),

    (3, "stage_space_navy", "pop",
     "Whenever you jump straight out of an unfinished 3 PM meeting into another chore, your brain never closes the first loop.",
     [("stressed", "center", "floating_tabs", "OPEN LOOPS"), ("thinking", "left", "meeting_bleed", "3 PM BLEED"), ("shocked", "right", "unclosed_ring", "STILL OPEN")]),

    (3, "stage_white_grey", "typewriter_tick",
     "Part of your processing power stays stuck in the background, replaying half-solved problems and unspoken replies.",
     [("stressed", "left", "tab_pileup", "14 OPEN TABS"), ("stressed", "right", "thought_bubbles", "BACKGROUND CPU")]),

    (3, "stage_white_grey", "pop",
     "Think of your prefrontal cortex like a laptop with fourteen heavy browser tabs silently running updates all afternoon.",
     [("curious", "right", "ram_full_bar", "95% FULL"), ("stressed", "left", "fan_spinning", "OVERHEATING")]),

    (3, "stage_white_grey", "pop",
     "Each unclosed loop steals a sliver of mental bandwidth—even if you swore you stopped thinking about it hours ago.",
     [("thinking", "left", "bandwidth_drain", "SILENT DRAIN"), ("stressed", "right", "sliver_lost", "RAM STOLEN")]),

    (3, "stage_white_grey", "thud",
     "By 5 PM, clicking one lightweight two-minute form is the straw that pushes your working RAM straight into buffering.",
     [("stressed", "closeup", "ram_crash", "BUFFERING"), ("shocked", "center", "spinning_wheel", "OVERLOAD")]),

    # --- Decision Fatigue + Act 3->4 Re-Hook (8:40 - 9:40) ---
    (3, "stage_white_tan", "whoosh",
     "Stack hundreds of tiny daily decisions on top—which interstate lane to take, what to order for lunch, how to phrase a text—",
     [("thinking", "left", "choice_counter", "100S OF CHOICES"), ("stressed", "right", "highway_choice", "MICRO-CHOICES")]),

    (3, "stage_white_tan", "pop",
     "And your brain hits energy-conservation mode, refusing to spend mental fuel on anything ambiguous.",
     [("stressed", "right", "battery_low", "8% LEFT"), ("thinking", "left", "low_power", "POWER SAVER")]),

    (3, "stage_white_tan", "typewriter_tick",
     "Even deciding whether to write 'Best' or 'Thanks' on a minor email suddenly feels like lifting fifty pounds.",
     [("stressed", "left", "email_signoff", "BEST OR THANKS?"), ("stressed", "right", "heavy_50lb", "50 POUNDS")]),

    (3, "stage_space_navy", "scratch",
     "That is also why standard hustle advice—just force yourself to grind harder—backfires spectacularly at five o'clock.",
     [("pointing", "center", "bad_advice_x", "PUSH HARDER?"), ("shocked", "right", "grit_cross", "BACKFIRES")]),

    (3, "stage_space_navy", "ding",
     "Beating yourself up spikes extra emotional stress, which only proves to your amygdala that the task really is a threat.",
     [("stressed", "left", "amygdala_shield", "ALARM LOUDER"), ("shocked", "right", "guilt_fuel", "MORE STRESS")]),

    (3, "stage_space_navy", "thud",
     "So if grinding harder clamps the lock tighter, how do behavioral scientists unfreeze a jammed brain in under sixty seconds?",
     [("thinking", "closeup", "key_lock", "HOW TO UNLOCK?"), ("curious", "center", "unlock_blueprint", "3-STEP KEY"), ("pointing", "right", "stopwatch_60s", "60 SECONDS")]),

    # =========================================================================
    # ACT 4: FLIPPING THE CIRCUIT & SESSION PAYOFF (~9:10 - 12:15)
    # =========================================================================
    (4, "stage_white_green", "whoosh",
     "The fix does not demand superhuman willpower—it works by disarming each of the three bottlenecks you just saw.",
     [("pointing", "left", "reset_card_1", "3 BOTTLENECKS"), ("celebrating", "right", "tool_kit", "NO WILLPOWER")]),

    # --- Step 1: Ready-to-Resume Note (Leroy & Glomb 2018) ---
    (4, "stage_white_green", "ding",
     "First, drain the attention residue before switching tasks: in 2018, Sophie Leroy and Theresa Glomb tested a fast intervention.",
     [("curious", "right", "resume_note", "STEP 1"), ("pointing", "left", "leroy_glomb", "2018 STUDY")]),

    (4, "stage_white_green", "pop",
     "Before stepping away from unfinished work, participants wrote a specific ready-to-resume plan—what they had finished and the exact next step.",
     [("pointing", "center", "sticky_plan", "READY TO RESUME"), ("thinking", "right", "exact_step", "EXACT ACTION"), ("neutral", "left", "notepad_line", "CONCRETE PLAN")]),

    (4, "stage_white_green", "ding",
     "Writing that concrete handoff note convinced the brain the open loop was safely parked, sharply reducing residue afterward.",
     [("celebrating", "left", "tabs_closed", "RAM CLEARED"), ("pointing", "right", "parked_loop", "LOOP PARKED")]),

    (4, "stage_white_grey", "typewriter_tick",
     "At 4:50 PM, spend thirty seconds writing one line for tomorrow morning so your brain lets go of the day's bigger projects.",
     [("neutral", "right", "notepad_line", "30 SECONDS"), ("celebrating", "left", "clear_desk", "MENTAL SPACE")]),

    # --- Step 2: Implementation Intentions (Peter Gollwitzer 1999) ---
    (4, "stage_white_green", "whoosh",
     "Second, stop negotiating with your mood at 5 PM—because a tired prefrontal cortex almost always loses that debate.",
     [("curious", "left", "gollwitzer_card", "STEP 2"), ("stressed", "right", "mood_debate", "STOP DEBATING")]),

    (4, "stage_white_green", "ding",
     "NYU psychologist Peter Gollwitzer mapped out a powerful bypass back in 1999 called implementation intentions.",
     [("pointing", "right", "if_then_gate", "GOLLWITZER"), ("curious", "left", "nyu_badge", "1999 STUDY")]),

    (4, "stage_space_navy", "pop",
     "Instead of vague promises like I will catch up tonight, you pre-program a rigid cue: if situation X happens, then I do Y.",
     [("thinking", "center", "vague_vs_ifthen", "IF -> THEN"), ("pointing", "left", "circuit_wire", "PRE-WIRED"), ("celebrating", "right", "if_then_gate", "RIGID CUE")]),

    (4, "stage_space_navy", "ding",
     "Across dozens of studies, if-then plans roughly doubled or tripled follow-through by handing control from willpower to your environment.",
     [("celebrating", "left", "cue_laptop_close", "2X - 3X ODDS"), ("pointing", "right", "auto_trigger", "ZERO DEBATE"), ("curious", "center", "env_cue", "ENVIRONMENT")]),

    (4, "stage_white_green", "pop",
     "Try one rule: if my clock hits 4:55 PM, then I stand up, take one breath, and open the single smallest reply before leaving.",
     [("celebrating", "right", "cue_example", "4:55 PM RULE"), ("pointing", "left", "one_reply", "1 SMALL REPLY"), ("neutral", "center", "breath_reset", "1 BREATH")]),

    (4, "stage_white_green", "typewriter_tick",
     "Notice there is zero heroic debate in that script—your brain simply follows a pre-loaded trigger the way it follows a green traffic light.",
     [("pointing", "left", "traffic_green", "GREEN LIGHT"), ("celebrating", "right", "auto_pilot_ok", "NO DEBATE")]),

    # --- Step 3: Shrink Entry Below the Amygdala Alarm ---
    (4, "stage_white_green", "whoosh",
     "Third, shrink the starting physical action until it slips completely underneath your amygdala's threat radar.",
     [("curious", "left", "shrink_bar", "STEP 3"), ("pointing", "right", "radar_duck", "BELOW RADAR")]),

    (4, "stage_white_green", "pop",
     "Never command your exhausted brain to finish the whole inbox—only command it to open the draft and type the greeting line.",
     [("pointing", "right", "draft_vs_finish", "OPEN != FINISH"), ("neutral", "left", "hello_line", "TYPE 1 LINE")]),

    (4, "stage_white_tan", "ding",
     "Once your fingers move for fifteen seconds, ambiguity vanishes, prediction error resets, and real momentum kicks in naturally.",
     [("thinking", "center", "action_first", "15s MOTION"), ("celebrating", "right", "spark_on", "ACTION -> DRIVE"), ("pointing", "left", "momentum_wave", "MOMENTUM")]),

    (4, "stage_white_green", "thud",
     "You stop waiting around to feel motivated first—because in human neurobiology, tiny motion builds motivation, not the other way around.",
     [("celebrating", "closeup", "padlock_open", "UNFROZEN"), ("pointing", "center", "motion_arrow", "MOTION FIRST"), ("celebrating", "right", "spark_on", "MOTIVATION")]),

    (4, "stage_white_green", "pop",
     "Once that tiny draft is open, finishing the two-line reply feels effortless because the emotional wall is already gone.",
     [("celebrating", "left", "send_button", "SENT!"), ("pointing", "right", "wall_crumbled", "WALL GONE")]),

    # --- Aha Resolution & Session Bridge (~11:50 - 12:45) ---
    (4, "stage_space_navy", "whoosh",
     "So tomorrow at 5 PM, when a two-minute task suddenly feels heavier than your entire 30-mile commute, notice what is actually happening.",
     [("pointing", "left", "recap_trio", "5 PM CHECK"), ("curious", "right", "commute_vs_form", "SEE THE LOOP"), ("thinking", "center", "tiny_vs_heavy", "30 MILES vs 2M")]),

    (4, "stage_space_navy", "ding",
     "Your discipline is not defective—your amygdala is chasing quick mood repair while attention residue clogs your working memory.",
     [("curious", "right", "brain_blueprint", "NOT BROKEN"), ("pointing", "left", "three_levers", "3 LEVERS")]),

    (4, "stage_white_green", "pop",
     "Park the open loop in one sentence, fire your if-then cue, and shrink the first move to fifteen seconds.",
     [("celebrating", "center", "checklist_done", "60s RESET"), ("celebrating", "right", "laptop_shut", "DONE BY 5:02")]),

    (4, "stage_space_navy", "whoosh",
     "Yet even after you conquer the 5 PM freeze and get home on time, there is a second weird trap waiting tonight.",
     [("curious", "closeup", "sleep_bridge", "NEXT MYSTERY"), ("thinking", "left", "home_night", "AT HOME...")]),

    (4, "stage_space_navy", "ding",
     "Why can you close your laptop on schedule, sleep a full eight hours, and still wake up completely drained before 10 AM?",
     [("stressed", "center", "tired_8hrs", "8 HRS -> TIRED?"), ("curious", "right", "morning_coffee", "STILL DRAINED?")]),

    (4, "stage_space_navy", "pop",
     "That morning exhaustion comes from a hidden evening recovery loop inside your nervous system—and we unpack it right here next.",
     [("pointing", "right", "next_video_card", "WATCH NEXT"), ("celebrating", "left", "end_arrow", "CURIOSITY")]),
]


def check_us_localization(text: str) -> list[str]:
    uk_words = [
        "behaviour", "realise", "colour", "grey", "analyse", "centre", "programme",
        "defence", "organise", "kilometre", "kilometres", "celsius",
    ]
    found = []
    low = text.lower()
    for w in uk_words:
        if re.search(rf"\b{re.escape(w)}\b", low):
            found.append(w)
    return found


def build_storyboard() -> dict:
    PROJECT_DIR.mkdir(parents=True, exist_ok=True)
    total_words = 0
    visual_beats = []
    sentences_out = []
    uk_hits = []
    beat_id = 1

    for sent_idx, (act, stage, sfx, text, visuals) in enumerate(SENTENCES, start=1):
        words = len(text.split())
        total_words += words
        hits = check_us_localization(text)
        for _, _, _, lbl in visuals:
            hits.extend(check_us_localization(lbl))
        if hits:
            uk_hits.append((sent_idx, hits))

        sent_entry = {
            "sentence_id": sent_idx,
            "act": act,
            "stage": stage,
            "sfx": sfx,
            "text": text,
            "word_count": words,
            "beat_ids": [],
        }
        for v_idx, (pose, framing, prop_type, label) in enumerate(visuals):
            b = {
                "beat_id": beat_id,
                "sentence_id": sent_idx,
                "part_index": v_idx,
                "part_total": len(visuals),
                "act": act,
                "stage": stage,
                "pose": pose,
                "framing": framing,
                "prop_type": prop_type,
                "label": label,
                "text": text,
                "scene_svg": f"scenes/beat_{beat_id:04d}.svg",
                "sfx": sfx if v_idx == 0 else "pop",
            }
            visual_beats.append(b)
            sent_entry["beat_ids"].append(beat_id)
            beat_id += 1
        sentences_out.append(sent_entry)

    payload = {
        "slug": "5-pm-brain-freeze",
        "channel": "The Curiosity Catalogue",
        "title": "The 5 PM Brain Freeze Explained",
        "sentence_count": len(sentences_out),
        "visual_beat_count": len(visual_beats),
        "total_words": total_words,
        "uk_spelling_hits": uk_hits,
        "sentences": sentences_out,
        "beats": visual_beats,
    }
    (PROJECT_DIR / "storyboard.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Also write human-readable script with [ON SCREEN: ...] cues
    lines = ["# The 5 PM Brain Freeze Explained — Full Script & Storyboard\n"]
    cur_act = 0
    for s in sentences_out:
        if s["act"] != cur_act:
            cur_act = s["act"]
            lines.append(f"\n## ACT {cur_act}\n")
        cues = " -> ".join(
            f"[{b['stage']} | {b['pose']} ({b['framing']}) | {b['prop_type']} '{b['label']}']"
            for b in visual_beats
            if b["sentence_id"] == s["sentence_id"]
        )
        lines.append(f"[ON SCREEN: {cues}]")
        lines.append(f"{s['text']}\n")
    (PROJECT_DIR / "script.md").write_text("\n".join(lines), encoding="utf-8")
    return payload


if __name__ == "__main__":
    data = build_storyboard()
    est_speech_sec = (data["total_words"] / 150.0) * 60.0
    est_pause_sec = (data["sentence_count"] - 1) * 0.28
    est_total_sec = est_speech_sec + est_pause_sec
    print(f"Sentences: {data['sentence_count']}, Visual Beats: {data['visual_beat_count']}")
    print(f"Total Words: {data['total_words']}")
    print(f"Est Speech: {est_speech_sec/60:.2f}m + Pauses: {est_pause_sec:.1f}s => Total: {est_total_sec/60:.2f} min")
    print(f"Avg visual shot duration: {est_total_sec / data['visual_beat_count']:.2f}s (target ~2.88s)")
    print(f"UK spelling hits: {data['uk_spelling_hits']}")
