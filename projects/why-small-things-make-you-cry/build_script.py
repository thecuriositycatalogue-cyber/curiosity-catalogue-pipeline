#!/usr/bin/env python3
"""Generate US-localized, multi-voice, 30 fps action-tagged script.json for 'Why 1 Tiny Moment Makes You Cry'."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

PROJECT_DIR = Path.home() / "youtube-channel/projects/why-small-things-make-you-cry"

# Tuple schema:
#   (act, stage, sfx, speaker, text, [(action, framing, prop_type, label), ...])
SENTENCES = [
    # =========================================================================
    # ACT 1: THE OVERFLOW PARADOX (~0:00 - 2:45)
    # =========================================================================
    (1, "stage_white_grey", "thud", "narrator",
     "You never broke down during a 4-hour crisis, yet 1 dropped $6 coffee makes you cry—why does delayed relief cost tears?",
     [("frantic_typing", "closeup", "clock_5pm", "4-HR CRISIS"), ("shocked_recoil", "left", "cold_coffee", "1 DROPPED CUP"), ("slumped_exhausted", "right", "tear_drop", "WHY CRY?")]),

    (1, "stage_sky", "whoosh", "narrator",
     "You drove 35 miles through traffic, survived tough meetings, and kept a steady face.",
     [("walking_in", "wide", "highway_commute", "35 MILES"), ("talking_explain", "left", "meeting_stack", "STEADY FACE")]),

    (1, "stage_white_tan", "scratch", "narrator",
     "Then at home, a dropped spoon or short text triggers instant tears.",
     [("shocked_recoil", "closeup", "tiny_email", "TINY TRIGGER"), ("slumped_exhausted", "center", "tear_overflow", "INSTANT TEARS")]),

    (1, "stage_space_navy", "ding", "narrator",
     "That reaction is not weakness—your nervous system is pulling a biological pressure valve, and understanding it changes how you handle stress.",
     [("pointing_chart", "left", "brain_wire", "NOT WEAKNESS"), ("talking_explain", "right", "unlock_blueprint", "PRESSURE VALVE"), ("thinking_scratch", "center", "scale_paradox", "BIOLOGY")]),

    (1, "stage_space_navy", "thud", "narrator",
     "Here is the hidden circuit behind why tiny inconveniences trigger tears—and why big emergencies rarely do.",
     [("thinking_scratch", "center", "scale_paradox", "THE CIRCUIT"), ("pointing_chart", "left", "key_lock", "WHY TINY THINGS?")]),

    # --- Relatable US Daily Mirror ---
    (1, "stage_white_grey", "whoosh", "quote",
     "Why am I crying over spilled coffee when I literally handled a budget crisis three hours ago without blinking?",
     [("slumped_exhausted", "closeup", "cold_coffee", "WHY NOW?"), ("thinking_scratch", "right", "mirror_question", "MAKES NO SENSE")]),

    (1, "stage_white_grey", "pop", "narrator",
     "That question shows up in American households every single evening—smart, capable adults embarrassed by a ten-second reaction.",
     [("talking_explain", "left", "office_desk", "EVERY EVENING"), ("slumped_exhausted", "right", "guilt_cloud", "EMBARRASSED")]),

    (1, "stage_white_grey", "typewriter_tick", "narrator",
     "At 10 AM, your manager moves a deadline; at noon, you eat lunch over your keyboard while answering Slack messages.",
     [("frantic_typing", "left", "slack_pings", "10 AM DEADLINE"), ("frantic_typing", "right", "inbox_100", "WORKING LUNCH")]),

    (1, "stage_sky", "pop", "narrator",
     "At 4:30 PM, someone cuts you off on the interstate without signaling, yet you grip the wheel and swallow the irritation.",
     [("walking_in", "wide", "traffic_cars", "4:30 PM TRAFFIC"), ("frantic_typing", "left", "highway_commute", "GRIP WHEEL")]),

    (1, "stage_white_grey", "typewriter_tick", "narrator",
     "While each crisis is happening, your sympathetic nervous system locks your body into pure survival and problem-solving mode.",
     [("frantic_typing", "left", "amygdala_alarm", "SURVIVAL MODE"), ("pointing_chart", "right", "laser_focus", "LOCKED IN")]),

    (1, "stage_white_grey", "pop", "narrator",
     "In survival mode, your brain actively deprioritizes emotional processing because crying during an emergency would slow your reaction.",
     [("pointing_chart", "left", "pfc_blueprint", "TASK FOCUS"), ("talking_explain", "right", "shield_down", "DELAYED FEELING")]),

    (1, "stage_white_tan", "pop", "narrator",
     "So you suppress frustration in meetings, swallow exhaustion on the highway, and tell yourself to stay composed until five o'clock.",
     [("frantic_typing", "left", "slack_pings", "SWALLOW STRESS"), ("walking_in", "wide", "highway_commute", "PUSH THROUGH")]),

    (1, "stage_white_tan", "scratch", "narrator",
     "Each micro-stressor looks harmless alone, yet together they quietly fill what psychologists call your emotional stress bucket.",
     [("pointing_chart", "left", "bucket_fill", "MICRO-STRESS"), ("shocked_recoil", "right", "ram_full_bar", "99% FULL")]),

    (1, "stage_white_tan", "typewriter_tick", "narrator",
     "Think of it like carrying fifty pounds of invisible groceries up three flights of stairs without putting a single bag down.",
     [("slumped_exhausted", "left", "heavy_50lb", "50 POUNDS"), ("slumped_exhausted", "right", "stairs_climb", "NO BREAK")]),

    (1, "stage_white_grey", "thud", "narrator",
     "By the time you step into a quiet seventy-two-degree kitchen, your bucket sits at ninety-nine percent capacity without a drop to spare.",
     [("slumped_exhausted", "left", "home_night", "72F KITCHEN"), ("shocked_recoil", "closeup", "last_drop", "99% FULL")]),

    (1, "stage_white_grey", "pop", "narrator",
     "The dropped cup or lukewarm text did not cause the pain—it was simply the single final drop that broke the rim.",
     [("pointing_chart", "left", "drop_overflow", "FINAL DROP"), ("slumped_exhausted", "right", "overflow_wave", "OVERFLOW")]),

    (1, "stage_space_navy", "ding", "narrator",
     "Even stranger, the moment your brain senses you are finally safe at home, your cognitive armor drops all at once.",
     [("thinking_scratch", "left", "shield_down", "ARMOR DROPS"), ("talking_explain", "right", "escape_door", "FINALLY SAFE")]),

    (1, "stage_space_navy", "pop", "quote",
     "Now that nobody is watching and nothing needs rescuing, every emotion I postponed since 9 AM hits at once.",
     [("slumped_exhausted", "closeup", "guilt_cloud", "POSTPONED"), ("shocked_recoil", "right", "overflow_wave", "ALL AT ONCE")]),

    (1, "stage_white_grey", "typewriter_tick", "narrator",
     "Notice the timing: you did not suddenly turn fragile at 6 PM—your brain simply waited until the danger flag cleared.",
     [("pointing_chart", "left", "clock_5pm", "6:00 PM SHIFT"), ("talking_explain", "right", "not_broken", "NOT FRAGILE")]),

    (1, "stage_white_grey", "pop", "narrator",
     "In American work culture, people judge that delayed release harshly because the trigger looks embarrassingly out of proportion.",
     [("slumped_exhausted", "left", "office_desk", "WORK CULTURE"), ("thinking_scratch", "right", "scale_paradox", "PROPORTION")]),

    # --- Act 1 -> Act 2 Re-Hook ---
    (1, "stage_space_navy", "whoosh", "narrator",
     "Wait—that explains why your tension waits until evening to overflow, yet it raises a far weirder biological mystery.",
     [("thinking_scratch", "center", "two_mysteries", "WAIT A SECOND"), ("pointing_chart", "right", "question_bolt", "BIOLOGY?")]),

    (1, "stage_space_navy", "thud", "narrator",
     "Humans are the only known species that sheds emotional tears—so why does your brain leak saltwater from your eyes when stressed?",
     [("shocked_recoil", "closeup", "tear_mystery", "ONLY HUMANS?"), ("thinking_scratch", "left", "brain_wire", "WHY TEARS?")]),

    # =========================================================================
    # ACT 2: WILLIAM FREY & THE CHEMISTRY OF EMOTIONAL TEARS (~2:45 - 5:30)
    # =========================================================================
    (2, "stage_white_grey", "whoosh", "narrator",
     "Most people assume all tears are basically identical—just salty water dripping down your cheeks whenever something stings.",
     [("talking_explain", "left", "myth_busted", "JUST WATER?"), ("thinking_scratch", "right", "tear_drop", "SAME FLUID?")]),

    (2, "stage_white_grey", "ding", "narrator",
     "Back in the 1980s, biochemist Dr. William Frey at St. Paul-Ramsey Medical Center in Minnesota put that assumption under a microscope.",
     [("pointing_chart", "left", "study_card", "WILLIAM FREY"), ("thinking_scratch", "right", "minnesota_lab", "1980S MINNESOTA")]),

    (2, "stage_white_grey", "pop", "narrator",
     "He sorted human tears into three distinct categories: baseline tears that protect your eyes, reflex tears from onions, and emotional tears.",
     [("pointing_chart", "left", "three_levers", "3 TEAR TYPES"), ("talking_explain", "right", "eye_shield", "BASAL / REFLEX"), ("thinking_scratch", "center", "chem_compare", "EMOTIONAL")]),

    (2, "stage_white_tan", "typewriter_tick", "narrator",
     "Basal tears quietly coat your cornea every time you blink, while reflex tears flood in only to wash away physical irritants like smoke.",
     [("talking_explain", "left", "eye_shield", "CORNEA SHIELD"), ("pointing_chart", "right", "onion_rinse", "WASH IRRITANTS")]),

    (2, "stage_white_tan", "typewriter_tick", "narrator",
     "Reflex tears triggered by onion fumes turned out to be roughly ninety-eight percent water and basic electrolytes built to rinse dust.",
     [("pointing_chart", "left", "water_98", "98% WATER"), ("talking_explain", "right", "onion_rinse", "REFLEX RINSE")]),

    (2, "stage_space_navy", "thud", "narrator",
     "Emotional tears, however, looked biochemically different—carrying noticeably higher concentrations of proteins, hormones, and stress neuropeptides.",
     [("shocked_recoil", "closeup", "chem_compare", "DIFFERENT!"), ("pointing_chart", "right", "protein_spike", "STRESS PROTEINS"), ("thinking_scratch", "left", "minnesota_lab", "HIGHER PROTEIN")]),

    (2, "stage_space_navy", "ding", "researcher",
     "Emotional tears contain elevated prolactin, stress-linked adrenocorticotropic hormone, and leucine-enkephalin—a natural pain-relieving compound.",
     [("talking_explain", "left", "hormone_list", "ACTH & ENKEPHALIN"), ("pointing_chart", "right", "pain_relief", "PAIN RELIEVER"), ("talking_explain", "center", "protein_spike", "PROLACTIN")]),

    (2, "stage_space_navy", "pop", "narrator",
     "Frey proposed an excretory insight: just as your lungs exhale waste gas and sweat cools heat, emotional crying vents built-up strain.",
     [("pointing_chart", "left", "release_valve", "EXCRETORY"), ("talking_explain", "right", "clear_desk", "STRESS VENT")]),

    (2, "stage_white_grey", "whoosh", "narrator",
     "Now modern researchers point out that tiny teardrops alone do not flush out your entire bloodstream's stress hormones.",
     [("thinking_scratch", "left", "scale_paradox", "NUANCE CHECK"), ("pointing_chart", "right", "drop_vs_blood", "TINY VOLUME")]),

    (2, "stage_white_grey", "pop", "narrator",
     "Yet Frey's lab work proved something crucial: emotional crying is wired into completely separate neural circuitry than physical eye irritation.",
     [("pointing_chart", "left", "brain_wire", "SEPARATE WIRING"), ("talking_explain", "right", "study_card", "PROVEN CIRCUIT")]),

    (2, "stage_white_grey", "typewriter_tick", "narrator",
     "Your limbic emotional centers—including the amygdala and hypothalamus—connect directly into the autonomic nerves controlling tear glands.",
     [("pointing_chart", "left", "amygdala_alarm", "LIMBIC LINK"), ("thinking_scratch", "right", "brain_wire", "AUTONOMIC NERVE")]),

    (2, "stage_white_tan", "scratch", "narrator",
     "When you force yourself to swallow tears during a stressful US workday, you do not erase that internal arousal—you just trap it.",
     [("frantic_typing", "left", "pressure_cooker", "TRAPPED STRESS"), ("slumped_exhausted", "right", "battery_low", "NO RELEASE"), ("shocked_recoil", "closeup", "pressure_cooker", "BOTTLED UP")]),

    (2, "stage_white_tan", "typewriter_tick", "narrator",
     "Your heart rate stays elevated, cortisol keeps circulating, and your jaw stays clenched long after the meeting ends.",
     [("frantic_typing", "closeup", "alarm_grow", "HIGH CORTISOL"), ("slumped_exhausted", "left", "shoulder_ache", "TIGHT CHEST")]),

    (2, "stage_white_tan", "pop", "narrator",
     "That is also why two people in the exact same room can react opposite ways—social conditioning trains many adults to clamp down fast.",
     [("talking_explain", "left", "social_signal", "CONDITIONED"), ("thinking_scratch", "right", "bad_advice_x", "CLAMPED DOWN")]),

    (2, "stage_white_grey", "whoosh", "narrator",
     "From childhood on, countless Americans are told to keep a stiff upper lip at school, on sports fields, and inside offices.",
     [("pointing_chart", "left", "office_desk", "STIFF UPPER LIP"), ("slumped_exhausted", "right", "shield_down", "SUPPRESSION")]),

    (2, "stage_white_grey", "pop", "quote",
     "If I tear up during a tense discussion, people will assume I cannot handle pressure or leadership.",
     [("frantic_typing", "closeup", "meeting_stack", "FEAR OF STIGMA"), ("slumped_exhausted", "left", "guilt_cloud", "STIGMA")]),

    (2, "stage_white_tan", "ding", "narrator",
     "Yet suppressing the physical tear response does not calm your amygdala—it forces your body to work overtime hiding the signal.",
     [("frantic_typing", "left", "amygdala_alarm", "WORKING 2X"), ("pointing_chart", "right", "pressure_cooker", "STILL ACTIVE")]),

    # --- Act 2 -> Act 3 Re-Hook ---
    (2, "stage_space_navy", "ding", "narrator",
     "Still, that leaves an even bigger puzzle: why do people feel strangely calm or sleepy ten minutes after a hard cry?",
     [("thinking_scratch", "center", "calm_after", "WHY SO CALM?"), ("pointing_chart", "right", "question_bolt", "POST-CRY SHIFT"), ("talking_explain", "left", "exhale_calm", "10 MIN LATER")]),

    (2, "stage_space_navy", "thud", "narrator",
     "If tears themselves do not flush enough hormones to change your mood, what exact switch inside your brain creates that sudden relief?",
     [("shocked_recoil", "closeup", "key_lock", "WHAT SWITCH?"), ("thinking_scratch", "left", "brain_blueprint", "BRAIN BRAKE")]),

    # =========================================================================
    # ACT 3: BIPHASIC AUTONOMIC REBOUND (VINGERHOETS & BYLSMA) (~5:30 - 8:20)
    # =========================================================================
    (3, "stage_white_grey", "whoosh", "narrator",
     "That calm wave is what psychologists Ad Vingerhoets, Lauren Bylsma, and Asmir Gracanin uncovered while tracking real crying physiology.",
     [("pointing_chart", "left", "researcher_duo", "VINGERHOETS"), ("talking_explain", "right", "study_card", "BYLSMA & GRACANIN"), ("thinking_scratch", "center", "heart_slow", "PHYSIOLOGY")]),

    (3, "stage_white_grey", "ding", "narrator",
     "Instead of one flat emotion, their autonomic measurements showed that crying is actually a two-stage biological shift.",
     [("pointing_chart", "left", "two_stage_graph", "2-STAGE SHIFT"), ("thinking_scratch", "right", "rpe_formula", "BIPHASIC")]),

    (3, "stage_white_tan", "thud", "narrator",
     "Stage one happens right as tears begin: your sympathetic nervous system spikes—raising arousal, breathing, and emotional intensity.",
     [("shocked_recoil", "left", "sympathetic_spike", "STAGE 1: SPIKE"), ("frantic_typing", "right", "alarm_grow", "FIGHT / FLIGHT"), ("shocked_recoil", "center", "sympathetic_spike", "HIGH AROUSAL")]),

    (3, "stage_white_green", "ding", "narrator",
     "Then comes stage two, which researchers describe as a parasympathetic rebound—your body's built-in rest-and-digest braking system.",
     [("talking_explain", "left", "para_brake", "STAGE 2: BRAKE"), ("pointing_chart", "right", "green_wave", "REST & DIGEST"), ("talking_explain", "center", "breath_reset", "PARASYMPATHETIC")]),

    (3, "stage_white_green", "pop", "researcher",
     "As crying peaks and subsides, parasympathetic activation slows heart rate and pulls an overheated nervous system back toward balance.",
     [("pointing_chart", "left", "heart_slow", "HEART RATE DROPS"), ("slumped_exhausted", "right", "breath_reset", "HOMEOSTASIS")]),

    (3, "stage_white_green", "typewriter_tick", "narrator",
     "Think of it like revving an engine near redline until an automatic governor steps in and brings the RPMs smoothly back down.",
     [("pointing_chart", "left", "ram_bars", "REDLINE"), ("talking_explain", "right", "green_wave", "GOVERNOR ON")]),

    (3, "stage_space_navy", "whoosh", "narrator",
     "That is why a person who cried for ninety seconds over spilled groceries often exhales deeply and feels weirdly lighter afterward.",
     [("slumped_exhausted", "left", "exhale_calm", "FEELS LIGHTER"), ("talking_explain", "right", "padlock_open", "BRAKE ENGAGED"), ("pointing_chart", "center", "stopwatch_60s", "90 SECONDS")]),

    (3, "stage_space_navy", "pop", "narrator",
     "The minor inconvenience was not the real cause—it was the safe excuse your parasympathetic system needed to hit reset.",
     [("pointing_chart", "left", "reset_card_1", "SAFE EXCUSE"), ("talking_explain", "right", "auto_trigger", "AUTONOMIC RESET")]),

    (3, "stage_space_navy", "ding", "narrator",
     "It even explains why a thirty-second heartwarming commercial can suddenly move you to tears after months of emotional numbness.",
     [("shocked_recoil", "left", "scroll_phone", "30s AD"), ("talking_explain", "right", "empathy_check", "EMPATHY GATE")]),

    (3, "stage_white_grey", "scratch", "narrator",
     "Crucially, Vingerhoets and Bylsma also found a catch that explains why crying does not always feel healing.",
     [("thinking_scratch", "left", "scale_paradox", "THE CATCH"), ("shocked_recoil", "right", "bad_advice_x", "CONTEXT MATTERS")]),

    (3, "stage_white_grey", "typewriter_tick", "narrator",
     "If you burst into tears in an unsupportive office or feel deeply ashamed while crying, that calming rebound gets blocked.",
     [("frantic_typing", "left", "office_desk", "WRONG SETTING"), ("slumped_exhausted", "right", "guilt_cloud", "SHAME BLOCKS IT"), ("shocked_recoil", "center", "bad_advice_x", "NO RELIEF")]),

    (3, "stage_white_tan", "pop", "narrator",
     "Because emotional crying also evolved as a social-attachment signal, your brain gauges whether the room around you feels safe.",
     [("talking_explain", "left", "social_signal", "SOCIAL SIGNAL"), ("thinking_scratch", "right", "safe_room", "SAFE OR UNSAFE?")]),

    (3, "stage_white_tan", "ding", "narrator",
     "When someone responds with calm empathy—or when you are alone without judgment—your nervous system completes the reset cleanly.",
     [("pointing_chart", "left", "empathy_check", "SAFE SUPPORT"), ("talking_explain", "right", "checklist_done", "CLEAN RESET"), ("slumped_exhausted", "center", "exhale_calm", "RELIEF")]),

    (3, "stage_white_grey", "pop", "narrator",
     "That explains why crying alone in your parked car before walking inside often brings instant clarity, while crying at work feels awful.",
     [("walking_in", "wide", "highway_commute", "PARKED CAR"), ("talking_explain", "right", "safe_room", "PRIVATE SPACE"), ("slumped_exhausted", "left", "exhale_calm", "CLARITY")]),

    (3, "stage_white_grey", "typewriter_tick", "narrator",
     "Your biology always asks two rapid questions first: am I safe from threat, and will this release cost me social standing?",
     [("thinking_scratch", "left", "two_mysteries", "2 QUESTIONS"), ("pointing_chart", "right", "safe_room", "SAFETY CHECK")]),

    (3, "stage_white_tan", "pop", "narrator",
     "Once safety wins, the tear reflex, slowed breathing, and post-cry sigh work together like one coordinated recovery system.",
     [("talking_explain", "left", "green_wave", "COORDINATED"), ("pointing_chart", "right", "breath_reset", "RECOVERY")]),

    # --- Act 3 -> Act 4 Re-Hook ---
    (3, "stage_space_navy", "whoosh", "narrator",
     "So crying over a tiny inconvenience is your body's emergency brake rescuing you from an overloaded day.",
     [("pointing_chart", "center", "brake_summary", "EMERGENCY BRAKE"), ("talking_explain", "left", "three_levers", "SELF-RESCUE")]),

    (3, "stage_space_navy", "thud", "narrator",
     "Yet nobody wants to hit that ninety-nine percent overflow cliff in a crowded grocery store—so how do you release pressure earlier?",
     [("shocked_recoil", "closeup", "store_crowd", "AVOID CLIFF"), ("thinking_scratch", "right", "key_lock", "3-STEP VALVE"), ("pointing_chart", "left", "bucket_fill", "DRAIN EARLY")]),

    # =========================================================================
    # ACT 4: THE 3-STEP PRESSURE-VALVE RESET & SESSION BRIDGE (~8:20 - 11:30)
    # =========================================================================
    (4, "stage_white_green", "whoosh", "narrator",
     "You do not need to suppress emotions or quit your job—you just need three small pressure valves before your bucket hits ninety-nine percent.",
     [("pointing_chart", "left", "reset_card_1", "3 VALVES"), ("talking_explain", "right", "tool_kit", "NO SUPPRESSION"), ("pointing_chart", "center", "checklist_done", "BEFORE 99%")]),

    (4, "stage_white_green", "ding", "narrator",
     "First, watch for the eighty percent warning signs—tight shoulders, short patience over minor texts, or staring blankly at a two-minute task.",
     [("pointing_chart", "left", "ram_bars", "80% WARNING"), ("thinking_scratch", "right", "tiny_email", "EARLY SIGNAL"), ("slumped_exhausted", "center", "shoulder_ache", "TIGHT SHOULDERS")]),

    (4, "stage_white_green", "pop", "quote",
     "Wait—I am not actually furious at this five-dollar parking receipt; my nervous system is simply running near capacity right now.",
     [("talking_explain", "left", "notepad_line", "NAME THE BUCKET"), ("thinking_scratch", "right", "receipt_pile", "$5 RECEIPT")]),

    (4, "stage_white_grey", "typewriter_tick", "narrator",
     "Labeling the overflow out loud shifts processing back toward your prefrontal cortex and stops the shame spiral on the spot.",
     [("pointing_chart", "left", "pfc_blueprint", "PFC BACK ON"), ("talking_explain", "right", "padlock_open", "SHAME STOPPED")]),

    (4, "stage_white_grey", "pop", "narrator",
     "Instead of fighting yourself for feeling weak, you recognize a simple mechanical signal that your afternoon pushed past its limit.",
     [("talking_explain", "left", "not_broken", "MECHANICAL SIGNAL"), ("pointing_chart", "right", "scale_paradox", "ZERO SHAME")]),

    (4, "stage_white_green", "whoosh", "narrator",
     "Second, give your autonomic system a deliberate ninety-second parasympathetic downshift right after your commute or hardest meeting.",
     [("pointing_chart", "left", "stopwatch_60s", "90s DOWNSHIFT"), ("slumped_exhausted", "right", "breath_reset", "AFTER COMMUTE"), ("walking_in", "left", "home_night", "TRANSITION")]),

    (4, "stage_white_green", "ding", "narrator",
     "Step away from screens, lengthen your exhale longer than your inhale for six breaths, and drop your shoulders away from your ears.",
     [("walking_in", "left", "no_screens", "NO SCREENS"), ("talking_explain", "right", "six_breaths", "LONG EXHALE"), ("slumped_exhausted", "center", "breath_reset", "6 BREATHS")]),

    (4, "stage_white_tan", "pop", "narrator",
     "Those slow exhales stimulate vagus-nerve braking manually, draining ten or twenty percent out of your bucket before dinner.",
     [("pointing_chart", "left", "green_wave", "VAGAL BRAKE"), ("talking_explain", "right", "bucket_drain", "DRAIN 20%")]),

    (4, "stage_white_tan", "typewriter_tick", "narrator",
     "Notice how different that ninety-second reset is from flopping onto the couch and scrolling bad news for forty-five minutes.",
     [("frantic_typing", "left", "scroll_phone", "FAKE REST"), ("pointing_chart", "right", "green_wave", "TRUE RESET")]),

    (4, "stage_white_green", "whoosh", "narrator",
     "Third, whenever real tears show up over something tiny in private, stop fighting them for sixty seconds and let the cycle finish.",
     [("slumped_exhausted", "left", "safe_room", "60s RELEASE"), ("talking_explain", "right", "para_brake", "FINISH CYCLE"), ("pointing_chart", "center", "stopwatch_60s", "LET IT FINISH")]),

    (4, "stage_white_green", "ding", "narrator",
     "Fighting a parasympathetic rebound mid-wave keeps your body stuck in stage-one sympathetic tension twice as long.",
     [("frantic_typing", "left", "bad_advice_x", "FIGHTING = STUCK"), ("pointing_chart", "right", "checklist_done", "LET IT PASS")]),

    (4, "stage_white_green", "pop", "narrator",
     "Once the wave passes, drink a glass of cold water, wash your face, and notice how noticeably quieter your thoughts suddenly feel.",
     [("talking_explain", "left", "exhale_calm", "QUIET MIND"), ("pointing_chart", "right", "checklist_done", "RESET COMPLETE"), ("walking_in", "left", "home_night", "GROUNDED")]),

    (4, "stage_white_tan", "typewriter_tick", "narrator",
     "Cold water across your cheeks even triggers a gentle mammalian dive reflex, reinforcing that parasympathetic heart-rate slowdown.",
     [("pointing_chart", "left", "heart_slow", "DIVE REFLEX"), ("talking_explain", "right", "green_wave", "SLOWER PULSE")]),

    (4, "stage_white_green", "pop", "narrator",
     "Combine early bucket awareness, a ninety-second post-commute downshift, and judgment-free release, and small triggers lose their ambush power.",
     [("pointing_chart", "left", "three_levers", "NO AMBUSH"), ("talking_explain", "right", "padlock_open", "IN CONTROL"), ("walking_in", "left", "checklist_done", "STEADY DAYS")]),

    # --- Aha Resolution & Session Bridge ---
    (4, "stage_space_navy", "whoosh", "narrator",
     "So the next time one dropped cup or a ten-second song makes your eyes sting after a heavy week, drop the self-criticism.",
     [("talking_explain", "left", "cold_coffee", "1 DROPPED CUP"), ("pointing_chart", "right", "not_broken", "NOT WEAKNESS"), ("slumped_exhausted", "center", "tear_drop", "DROP GUILT")]),

    (4, "stage_space_navy", "ding", "narrator",
     "Your biology is not malfunctioning—it is pulling an ancient autonomic brake to protect you from carrying ninety-nine percent tension overnight.",
     [("pointing_chart", "left", "brain_blueprint", "SMART BIOLOGY"), ("talking_explain", "right", "green_wave", "PROTECTING YOU")]),

    (4, "stage_white_green", "pop", "narrator",
     "Catch the eighty percent warning, drain your bucket for ninety seconds after work, and let safe releases finish cleanly.",
     [("pointing_chart", "left", "three_levers", "3 VALVES"), ("talking_explain", "right", "checklist_done", "RESET FAST")]),

    (4, "stage_space_navy", "pop", "narrator",
     "Of course, that same late-day overload is also why a two-minute email at 5 PM can suddenly feel heavier than thirty miles of traffic.",
     [("thinking_scratch", "closeup", "clock_5pm", "5:00 PM LINK"), ("pointing_chart", "right", "tiny_email", "2-MIN FREEZE")]),

    (4, "stage_space_navy", "ding", "narrator",
     "If you want to see how that exact amygdala-and-dopamine freeze hijacks your focus—and the 60-second fix—watch this episode next.",
     [("pointing_chart", "right", "next_video_card", "WATCH NEXT"), ("talking_explain", "left", "end_arrow", "CURIOSITY")]),
]


def check_us_localization(text: str) -> list[str]:
    uk_words = [
        "behaviour", "realise", "colour", "grey", "analyse", "centre", "programme",
        "defence", "organise", "kilometre", "kilometres", "celsius",
    ]
    low = text.lower()
    return [w for w in uk_words if re.search(rf"\b{re.escape(w)}\b", low)]


def main() -> None:
    PROJECT_DIR.mkdir(parents=True, exist_ok=True)
    total_words = 0
    sentences_out = []
    beats_out = []
    uk_hits = []
    beat_id = 1

    for s_idx, (act, stage, sfx, speaker, text, visuals) in enumerate(SENTENCES, start=1):
        words = len(text.split())
        total_words += words
        hits = check_us_localization(text)
        for _, _, _, lbl in visuals:
            hits.extend(check_us_localization(lbl))
        if hits:
            uk_hits.append((s_idx, hits))

        sent_obj = {
            "sentence_id": s_idx,
            "act": act,
            "stage": stage,
            "sfx": sfx,
            "speaker": speaker,
            "text": text,
            "word_count": words,
            "beat_ids": [],
        }
        for v_i, (action, framing, prop_type, label) in enumerate(visuals):
            beats_out.append({
                "beat_id": beat_id,
                "sentence_id": s_idx,
                "part_index": v_i,
                "part_total": len(visuals),
                "act": act,
                "stage": stage,
                "speaker": speaker,
                "action": action,
                "framing": framing,
                "prop_type": prop_type,
                "label": label,
                "text": text,
                "scene_svg": f"scenes/beat_{beat_id:04d}_f1.svg",
                "sfx": sfx if v_i == 0 else "pop",
            })
            sent_obj["beat_ids"].append(beat_id)
            beat_id += 1
        sentences_out.append(sent_obj)

    payload = {
        "slug": "why-small-things-make-you-cry",
        "channel": "The Curiosity Catalogue",
        "title": "Why 1 Tiny Moment Makes You Cry",
        "sentence_count": len(sentences_out),
        "visual_beat_count": len(beats_out),
        "total_words": total_words,
        "uk_spelling_hits": uk_hits,
        "sentences": sentences_out,
        "beats": beats_out,
    }
    (PROJECT_DIR / "script.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Write readable script.md
    lines = ["# Why 1 Tiny Moment Makes You Cry — Multi-Voice Script & 30fps Storyboard\n"]
    cur_act = 0
    for s in sentences_out:
        if s["act"] != cur_act:
            cur_act = s["act"]
            lines.append(f"\n## ACT {cur_act}\n")
        cues = " -> ".join(
            f"[{b['stage']} | {b['action']} ({b['framing']}) | {b['prop_type']} '{b['label']}']"
            for b in beats_out
            if b["sentence_id"] == s["sentence_id"]
        )
        lines.append(f"[ON SCREEN: {cues}] ({s['speaker']})")
        lines.append(f"{s['text']}\n")
    (PROJECT_DIR / "script.md").write_text("\n".join(lines), encoding="utf-8")

    est_total_sec = (total_words / 150.0) * 60.0 + (len(sentences_out) - 1) * 0.28
    print(f"Sentences: {len(sentences_out)}, Beats: {len(beats_out)}, Words: {total_words}")
    print(f"Est Runtime: {est_total_sec/60:.2f} min ({est_total_sec / len(beats_out):.2f}s/beat)")
    print("Speakers:", Counter(s["speaker"] for s in sentences_out))
    print("Actions:", Counter(b["action"] for b in beats_out))
    print("UK hits:", uk_hits)


if __name__ == "__main__":
    main()