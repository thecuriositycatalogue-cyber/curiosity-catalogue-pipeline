#!/usr/bin/env python3
"""Generate US-localized, multi-voice, 6-layout 30 fps script.json for 'Why 1 Silent Pause Commands Any Room'."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

# Tuple schema:
#   (act, stage, sfx, speaker, text, [(layout, action, framing, prop_type, label), ...])
SENTENCES = [
    # =========================================================================
    # ACT 1: THE OVER-TALKING TRAP (~0:00 - 2:45)
    # =========================================================================
    (1, "stage_white_grey", "thud", "narrator",
     "Why do you lose respect in 10 minutes while 1 quiet person steals your room with 6 words?",
     [
         ("full_scene_action", "frantic_typing", "left", "office_desk", "10 MINUTES"),
         ("closeup_reaction", "shocked_recoil", "closeup", "alarm", "6 WORDS"),
         ("giant_metaphor", "slumped_exhausted", "left", "shadow_room", "STOLEN ROOM"),
     ]),

    (1, "stage_white_grey", "whoosh", "narrator",
     "It is 9:00 AM on a Monday, and you spent all Sunday night preparing twenty airtight slides for this meeting.",
     [
         ("full_scene_action", "walking_in", "left", "office_desk", "9:00 AM MONDAY"),
         ("big_stat", "talking_explain", "left", "slides", "20 SLIDES"),
     ]),

    (1, "stage_white_tan", "None", "narrator",
     "The second someone pushes back on slide four, your heart jumps and you start talking twice as fast to defend every line.",
     [
         ("closeup_reaction", "frantic_typing", "closeup", "amygdala_alarm", "2X SPEED"),
         ("simple_chart", "pointing_chart", "left", "spike_curve", "HEART SPIKE"),
     ]),

    (1, "stage_space_navy", "ding", "narrator",
     "Then the quietest person at the table leans back, pauses for three seconds, and asks one calm question that shifts every head in the room.",
     [
         ("big_stat", "thinking_scratch", "left", "clock", "3 SECONDS"),
         ("contrast_verdict", "talking_explain", "center", "if_then", "NOISE VS CALM"),
     ]),

    (1, "stage_space_navy", "thud", "narrator",
     "That authority is not magic—your brain reads restraint as high status and speed as panic, and learning why changes every room you walk into.",
     [
         ("giant_metaphor", "slumped_exhausted", "left", "lock", "THE SIGNAL"),
         ("full_scene_action", "talking_explain", "left", "desk", "OWN THE ROOM"),
     ]),

    (1, "stage_white_grey", "whoosh", "quote",
     "Wait—I had all the data and did all the work, so why did everyone listen to the person who barely spoke?",
     [
         ("closeup_reaction", "thinking_scratch", "closeup", "mirror_question", "WHY THEM?"),
         ("contrast_verdict", "talking_explain", "center", "myth_vs_fix", "DATA VS STATUS"),
     ]),

    (1, "stage_white_grey", "None", "narrator",
     "Across American offices, client calls, and family dinners, smart people accidentally talk themselves down the status ladder every day.",
     [
         ("full_scene_action", "frantic_typing", "left", "laptop", "EVERY CALL"),
         ("simple_chart", "pointing_chart", "left", "bar_drop", "STATUS DROP"),
         ("closeup_reaction", "slumped_exhausted", "closeup", "sweat", "SELF-DOUBT"),
     ]),

    (1, "stage_white_tan", "None", "narrator",
     "Look closely at what happens in the first thirty seconds when someone feels cornered on a Zoom call or in a conference room.",
     [
         ("big_stat", "talking_explain", "left", "clock", "30 SECONDS"),
         ("closeup_reaction", "shocked_recoil", "closeup", "email", "CORNERED"),
         ("full_scene_action", "frantic_typing", "left", "laptop", "ZOOM CALL"),
     ]),

    (1, "stage_white_tan", "None", "narrator",
     "First comes the nervous disclaimer: sorry to interrupt, I just wanted to quickly add one tiny thing if that makes sense.",
     [
         ("contrast_verdict", "slumped_exhausted", "center", "if_then", "WEAK OPENER"),
         ("full_scene_action", "frantic_typing", "left", "inbox", "OVER-APOLOGY"),
         ("big_stat", "slumped_exhausted", "left", "stop", "JUST SORRY"),
     ]),

    (1, "stage_white_grey", "None", "narrator",
     "Next comes the flood of extra justification—three different examples where one clear sentence would have landed ten times harder.",
     [
         ("giant_metaphor", "slumped_exhausted", "left", "bucket", "WORD FLOOD"),
         ("big_stat", "pointing_chart", "left", "stack", "1 SENTENCE"),
         ("simple_chart", "pointing_chart", "left", "bar_drop", "IMPACT LOST"),
     ]),

    (1, "stage_white_grey", "scratch", "narrator",
     "Here is the painful catch: the harder you try to sound convincing by adding more words, the less certain you actually look.",
     [
         ("closeup_reaction", "thinking_scratch", "closeup", "brain", "LESS TRUST"),
         ("simple_chart", "pointing_chart", "left", "inverse_curve", "MORE WORDS"),
         ("contrast_verdict", "talking_explain", "center", "myth_vs_fix", "THE CATCH"),
     ]),

    (1, "stage_space_navy", "None", "narrator",
     "Meanwhile, the calm person in the corner refuses to rush, keeps their shoulders relaxed, and lets silence do half the heavy lifting.",
     [
         ("full_scene_action", "talking_explain", "left", "office", "CALM ANCHOR"),
         ("big_stat", "thinking_scratch", "left", "lock", "ZERO RUSH"),
     ]),

    (1, "stage_space_navy", "ding", "narrator",
     "People often mistake that quiet composure for coldness or shyness, when in reality it is a deliberate control of pacing and tension.",
     [
         ("contrast_verdict", "talking_explain", "center", "myth_vs_fix", "SHY VS CALM"),
         ("closeup_reaction", "talking_explain", "closeup", "brain", "CONTROLLED"),
     ]),

    (1, "stage_white_grey", "None", "quote",
     "Whenever a call gets tense, I feel physical pressure in my chest to fill the gap before anyone thinks I have nothing to say.",
     [
         ("giant_metaphor", "slumped_exhausted", "left", "weight", "CHEST PRESSURE"),
         ("full_scene_action", "frantic_typing", "left", "laptop", "FILL THE GAP"),
     ]),

    (1, "stage_white_grey", "None", "narrator",
     "That urge to fill the gap feels protective in the moment, yet it quietly hands control of the room to whoever stays unbothered.",
     [
         ("simple_chart", "pointing_chart", "left", "bar_compare", "CONTROL SHIFT"),
         ("closeup_reaction", "shocked_recoil", "closeup", "alarm", "HANDS IT OVER"),
     ]),

    # --- Act 1 -> Act 2 Re-Hook ---
    (1, "stage_space_navy", "whoosh", "narrator",
     "That explains why over-talking backfires in meetings, yet it opens a much deeper question about human social wiring.",
     [
         ("big_stat", "thinking_scratch", "left", "brain", "SOCIAL WIRING"),
         ("full_scene_action", "walking_in", "left", "campfire", "ANCIENT RULE"),
     ]),

    (1, "stage_space_navy", "thud", "narrator",
     "Why does an entire room instinctively defer to the person who speaks less—even when someone else knows more facts?",
     [
         ("giant_metaphor", "slumped_exhausted", "left", "shadow", "WHY DEFER?"),
         ("closeup_reaction", "thinking_scratch", "closeup", "question", "STATUS SIGNAL"),
     ]),

    # =========================================================================
    # ACT 2: THE PSYCHOLOGY & SOCIAL SIGNAL OF RESTRAINT (~2:45 - 5:45)
    # =========================================================================
    (2, "stage_white_grey", "whoosh", "narrator",
     "For decades, most career advice claimed the loudest, most talkative person in the room always walks away with the most influence.",
     [
         ("contrast_verdict", "talking_explain", "center", "myth_vs_fix", "LOUD MYTH"),
         ("full_scene_action", "frantic_typing", "left", "office", "NOISE BIAS"),
     ]),

    (2, "stage_white_grey", "ding", "researcher",
     "Behavioral research shows that groups constantly scan for subtle composure cues before deciding whose judgment feels safe to trust.",
     [
         ("simple_chart", "pointing_chart", "left", "cue_chart", "TRUST CUES"),
         ("big_stat", "talking_explain", "left", "brain", "SAFE TO TRUST"),
     ]),

    (2, "stage_white_tan", "None", "narrator",
     "In 2009, psychologists Cameron Anderson and Gavin Kilduff at UC Berkeley studied how individuals actually gain influence inside collaborative groups.",
     [
         ("full_scene_action", "talking_explain", "left", "desk", "UC BERKELEY"),
         ("closeup_reaction", "thinking_scratch", "closeup", "study", "2009 STUDY"),
     ]),

    (2, "stage_white_tan", "None", "narrator",
     "They found that groups do not reward chaotic volume—they grant influence to people who project calm certainty and decisive focus.",
     [
         ("contrast_verdict", "pointing_chart", "center", "if_then", "VOLUME VS POISE"),
         ("simple_chart", "pointing_chart", "left", "bar_compare", "POISE WINS"),
     ]),

    (2, "stage_space_navy", "None", "narrator",
     "Think back to how human groups survived long before Zoom calls, slide decks, or corporate cubicles existed.",
     [
         ("full_scene_action", "walking_in", "left", "campfire", "EARLY TRIBES"),
         ("giant_metaphor", "slumped_exhausted", "left", "shadow", "GROUP SURVIVAL"),
     ]),

    (2, "stage_space_navy", "thud", "narrator",
     "Around a campfire or during a real crisis, the panicked voice shouting ten theories at once signaled danger, not leadership.",
     [
         ("closeup_reaction", "shocked_recoil", "closeup", "alarm", "PANIC SIGNAL"),
         ("big_stat", "pointing_chart", "left", "warning", "HIGH THREAT"),
     ]),

    (2, "stage_space_navy", "None", "narrator",
     "The person who stayed composed, scanned the horizon, and spoke only when necessary signaled they had margin to spare.",
     [
         ("full_scene_action", "talking_explain", "left", "campfire", "CALM LEADER"),
         ("contrast_verdict", "talking_explain", "center", "if_then", "MARGIN = POWER"),
     ]),

    (2, "stage_white_grey", "ding", "narrator",
     "Psychologist Dr. Robert Cialdini popularized a related trigger in persuasion science: the scarcity principle.",
     [
         ("big_stat", "pointing_chart", "left", "diamond", "SCARCITY"),
         ("simple_chart", "pointing_chart", "left", "scarcity_curve", "LESS = HIGHER VALUE"),
     ]),

    (2, "stage_white_grey", "None", "narrator",
     "Anything handed out endlessly in bulk feels cheap to the human brain, and spoken words follow that exact same economic rule.",
     [
         ("giant_metaphor", "slumped_exhausted", "left", "bucket", "WORD GLUT"),
         ("contrast_verdict", "talking_explain", "center", "if_then", "CHEAP VS RARE"),
     ]),

    (2, "stage_white_tan", "None", "narrator",
     "When a coworker speaks nonstop for eight straight minutes, listeners mentally tune out half of what they hear.",
     [
         ("big_stat", "frantic_typing", "left", "clock", "8 MINUTES"),
         ("closeup_reaction", "slumped_exhausted", "closeup", "sleep", "TUNED OUT"),
     ]),

    (2, "stage_white_tan", "None", "narrator",
     "When a quiet colleague speaks twice in an hour, the entire table leans forward because scarcity creates instant perceived value.",
     [
         ("full_scene_action", "talking_explain", "left", "desk", "TWICE AN HOUR"),
         ("simple_chart", "pointing_chart", "left", "bar_compare", "ATTENTION SPIKE"),
         ("big_stat", "talking_explain", "left", "diamond", "RARE SIGNAL"),
     ]),

    (2, "stage_sky", "None", "narrator",
     "Notice how the same effect shows up in text messages: a frantic five-paragraph wall triggers fatigue, while two calm lines command immediate focus.",
     [
         ("contrast_verdict", "talking_explain", "center", "if_then", "WALL VS 2 LINES"),
         ("full_scene_action", "frantic_typing", "left", "email", "TEXT NOISE"),
     ]),

    (2, "stage_sky", "whoosh", "narrator",
     "Add a second force documented in 1999 by NYU psychologists Tanya Chartrand and John Bargh: nonconscious mimicry, or the Chameleon Effect.",
     [
         ("big_stat", "talking_explain", "left", "brain", "NYU 1999"),
         ("closeup_reaction", "thinking_scratch", "closeup", "mirror", "CHAMELEON EFFECT"),
         ("simple_chart", "pointing_chart", "left", "sync_curve", "MIMICRY"),
     ]),

    (2, "stage_sky", "None", "narrator",
     "Humans automatically mirror the facial tension, breathing tempo, and emotional baseline of the most grounded person nearby.",
     [
         ("full_scene_action", "walking_in", "left", "highway", "MOOD MIRROR"),
         ("simple_chart", "pointing_chart", "left", "sync_curve", "NERVOUS SYNC"),
         ("giant_metaphor", "talking_explain", "left", "spotlight", "ANCHOR EFFECT"),
     ]),

    (2, "stage_white_grey", "None", "narrator",
     "If you speed up to match an anxious client, their brain reads confirmation that something truly is wrong.",
     [
         ("closeup_reaction", "frantic_typing", "closeup", "alarm", "ANXIETY LOOP"),
         ("contrast_verdict", "slumped_exhausted", "center", "if_then", "MIRROR PANIC"),
         ("full_scene_action", "frantic_typing", "left", "laptop", "ESCALATION"),
     ]),

    (2, "stage_white_grey", "ding", "narrator",
     "If you slow down, drop your volume slightly, and hold steady eye contact, their nervous system gradually downshifts to meet yours.",
     [
         ("simple_chart", "talking_explain", "left", "drop_curve", "NERVOUS RESET"),
         ("full_scene_action", "talking_explain", "left", "office", "ANCHOR THE ROOM"),
         ("big_stat", "talking_explain", "left", "check", "CO-REGULATION"),
     ]),

    # --- Act 2 -> Act 3 Re-Hook ---
    (2, "stage_space_navy", "whoosh", "narrator",
     "Yet knowing that calm restraint commands respect still runs straight into an uncomfortable biological wall.",
     [
         ("giant_metaphor", "slumped_exhausted", "left", "lock", "BIOLOGICAL WALL"),
         ("closeup_reaction", "shocked_recoil", "closeup", "clock", "WHY SO HARD?"),
     ]),

    (2, "stage_space_navy", "thud", "narrator",
     "If a three-second silence gives you so much leverage, why does sitting in it feel like holding your breath underwater?",
     [
         ("big_stat", "thinking_scratch", "left", "clock", "3-SEC SILENCE"),
         ("full_scene_action", "frantic_typing", "left", "laptop", "UNDERWATER"),
     ]),

    # =========================================================================
    # ACT 3: WHY SILENCE TRIGGERS YOUR BRAIN'S ALARM (~5:45 - 8:30)
    # =========================================================================
    (3, "stage_white_grey", "whoosh", "narrator",
     "The answer starts inside your threat-detection circuit: your brain did not evolve to enjoy awkward silence.",
     [
         ("closeup_reaction", "shocked_recoil", "closeup", "brain", "THREAT ALARM"),
         ("simple_chart", "pointing_chart", "left", "spike_curve", "REJECTION FEAR"),
     ]),

    (3, "stage_white_grey", "None", "researcher",
     "Social psychology experiments by Namkje Koudenburg and colleagues showed that even a brief four-second silence in conversation spikes feelings of rejection.",
     [
         ("big_stat", "pointing_chart", "left", "clock", "4 SECONDS"),
         ("full_scene_action", "talking_explain", "left", "desk", "2011 STUDY"),
     ]),

    (3, "stage_white_tan", "None", "narrator",
     "To an ancient social brain, sudden silence meant you just lost group approval—and losing the group once meant real danger.",
     [
         ("giant_metaphor", "slumped_exhausted", "left", "shadow", "EXILE RISK"),
         ("contrast_verdict", "talking_explain", "center", "if_then", "OLD FEAR"),
     ]),

    (3, "stage_white_tan", "None", "narrator",
     "So the instant a room goes quiet after you state a price, pitch an idea, or set a boundary, your amygdala fires an emergency flare.",
     [
         ("closeup_reaction", "frantic_typing", "closeup", "amygdala_alarm", "EMERGENCY FLARE"),
         ("full_scene_action", "frantic_typing", "left", "email", "POST-PITCH"),
     ]),

    (3, "stage_white_grey", "scratch", "narrator",
     "To shut off that uncomfortable silence, people do the worst thing possible: they negotiate against themselves before anyone even objects.",
     [
         ("contrast_verdict", "slumped_exhausted", "center", "myth_vs_fix", "SELF-SABOTAGE"),
         ("giant_metaphor", "slumped_exhausted", "left", "bucket", "GIVE IT AWAY"),
     ]),

    (3, "stage_white_grey", "None", "quote",
     "Our fee is five thousand dollars—well, actually, we can probably trim that down if your budget is tight this quarter.",
     [
         ("big_stat", "frantic_typing", "left", "dollar", "$5,000 -> LESS"),
         ("closeup_reaction", "slumped_exhausted", "closeup", "sweat", "BLURTED OUT"),
     ]),

    (3, "stage_space_navy", "ding", "narrator",
     "Look at what happened there: the buyer had not even said no, yet the speaker's discomfort with three quiet seconds gave away half their leverage.",
     [
         ("simple_chart", "pointing_chart", "left", "bar_drop", "LEVERAGE LOST"),
         ("full_scene_action", "slumped_exhausted", "left", "desk", "ZERO OBJECTION"),
         ("giant_metaphor", "slumped_exhausted", "left", "bucket", "HALF GONE"),
     ]),

    (3, "stage_space_navy", "None", "narrator",
     "There is a second reason over-talking weakens your message, rooted in Nobel laureate Daniel Kahneman's work on cognitive ease.",
     [
         ("big_stat", "talking_explain", "left", "brain", "COGNITIVE EASE"),
         ("closeup_reaction", "thinking_scratch", "closeup", "study", "KAHNEMAN"),
         ("simple_chart", "pointing_chart", "left", "cue_chart", "FLUIDITY"),
     ]),

    (3, "stage_white_grey", "None", "narrator",
     "Human working memory is small, so when you bury your point under ten caveats and rapid-fire backstories, listeners feel mental friction.",
     [
         ("giant_metaphor", "slumped_exhausted", "left", "ram", "MENTAL FRICTION"),
         ("simple_chart", "pointing_chart", "left", "ram_bar", "99% LOAD"),
         ("closeup_reaction", "slumped_exhausted", "closeup", "sweat", "OVERLOADED"),
     ]),

    (3, "stage_white_grey", "None", "narrator",
     "Mental friction feels suspicious—even when your facts are completely right—whereas crisp, unhurried phrasing feels effortless and true.",
     [
         ("contrast_verdict", "talking_explain", "center", "if_then", "CLUTTER VS CRISP"),
         ("closeup_reaction", "talking_explain", "closeup", "brain", "EFFORTLESS"),
         ("big_stat", "talking_explain", "left", "check", "CLEAR = TRUE"),
     ]),

    (3, "stage_white_tan", "None", "narrator",
     "You see this exact contrast in high-stakes rooms from courtroom cross-examinations to executive board meetings.",
     [
         ("full_scene_action", "walking_in", "left", "office", "BOARDROOM"),
         ("big_stat", "pointing_chart", "left", "scale", "HIGH STAKES"),
     ]),

    (3, "stage_white_tan", "thud", "narrator",
     "The nervous junior presenter reads forty bullet points fast to prove they worked hard, and gets interrupted in ninety seconds.",
     [
         ("closeup_reaction", "shocked_recoil", "closeup", "slides", "INTERRUPTED"),
         ("big_stat", "frantic_typing", "left", "clock", "90 SECONDS"),
     ]),

    (3, "stage_space_navy", "None", "narrator",
     "The seasoned decision-maker states one clear verdict, closes their notebook, and lets the room react first.",
     [
         ("full_scene_action", "talking_explain", "left", "desk", "ONE VERDICT"),
         ("contrast_verdict", "talking_explain", "center", "if_then", "LESS = WEIGHT"),
     ]),

    (3, "stage_white_grey", "None", "narrator",
     "Think about a tough dinner conversation or a car dealership desk where someone pushes hard for a quick commitment.",
     [
         ("full_scene_action", "walking_in", "left", "highway", "HARD PUSH"),
         ("giant_metaphor", "slumped_exhausted", "left", "lock", "PRESSURE PLAY"),
     ]),

    (3, "stage_white_grey", "None", "quote",
     "If I just keep nodding silently instead of rushing to defend my answer, the other person usually reveals what they really want.",
     [
         ("closeup_reaction", "thinking_scratch", "closeup", "mirror", "QUIET MIRROR"),
         ("simple_chart", "pointing_chart", "left", "cue_chart", "REAL MOTIVE"),
     ]),

    (3, "stage_white_tan", "ding", "narrator",
     "Even experienced negotiators rely on this reflex because humans hate leaving an open loop hanging in the air.",
     [
         ("big_stat", "talking_explain", "left", "lock", "OPEN LOOP"),
         ("contrast_verdict", "talking_explain", "center", "if_then", "RUSH VS HOLD"),
     ]),

    (3, "stage_white_tan", "None", "narrator",
     "Whoever resists the urge to fill the air first learns more, concedes less, and frames what gets decided next.",
     [
         ("full_scene_action", "talking_explain", "left", "desk", "HOLD FRAME"),
         ("simple_chart", "pointing_chart", "left", "bar_compare", "MORE LEVERAGE"),
     ]),

    # --- Act 3 -> Act 4 Re-Hook ---
    (3, "stage_space_navy", "whoosh", "narrator",
     "Spotting why anxious noise hurts you is clear enough—so what is the practical move without coming across cold, awkward, or silent for no reason?",
     [
         ("closeup_reaction", "thinking_scratch", "closeup", "question", "NOT ROBOTIC"),
         ("big_stat", "talking_explain", "left", "blueprint", "3 MOVES"),
     ]),

    (3, "stage_space_navy", "ding", "narrator",
     "Here are three simple behavioral shifts that turn quiet composure into immediate room authority starting today.",
     [
         ("simple_chart", "pointing_chart", "left", "plan_bars", "3 SHIFTS"),
         ("full_scene_action", "talking_explain", "left", "office", "START TODAY"),
     ]),

    # =========================================================================
    # ACT 4: THE 3-SECOND CALM PROTOCOL & SESSION PAYOFF (~8:30 - 11:30)
    # =========================================================================
    (4, "stage_white_green", "whoosh", "narrator",
     "Shift number one is the three-second anchor: wait two to three silent beats after someone finishes speaking before you reply.",
     [
         ("big_stat", "talking_explain", "left", "clock", "WAIT 3 BEATS"),
         ("full_scene_action", "thinking_scratch", "left", "desk", "PAUSE FIRST"),
         ("closeup_reaction", "thinking_scratch", "closeup", "clock", "COUNT THREE"),
     ]),

    (4, "stage_white_green", "None", "narrator",
     "That short pause does three things at once: it slows your breath, signals you actually weighed their words, and kills defensive blurting.",
     [
         ("simple_chart", "pointing_chart", "left", "drop_curve", "LOWER PULSE"),
         ("closeup_reaction", "talking_explain", "closeup", "brain", "NO BLURTING"),
         ("big_stat", "talking_explain", "left", "check", "3 BENEFITS"),
     ]),

    (4, "stage_white_grey", "None", "narrator",
     "Notice how rarely people expect instant reflexes from high-trust leaders—thoughtful pacing makes even simple answers carry twice the weight.",
     [
         ("contrast_verdict", "talking_explain", "center", "if_then", "REFLEX VS POISE"),
         ("giant_metaphor", "talking_explain", "left", "scale", "2X WEIGHT"),
         ("full_scene_action", "talking_explain", "left", "office", "CALM PACE"),
     ]),

    (4, "stage_white_green", "ding", "narrator",
     "Shift number two is landing the plane: cut the trailing justification and let your main sentence stand on its own.",
     [
         ("big_stat", "pointing_chart", "left", "stop", "STOP EARLY"),
         ("full_scene_action", "talking_explain", "left", "laptop", "LAND THE PLANE"),
         ("simple_chart", "pointing_chart", "left", "bar_compare", "SHARP POINT"),
     ]),

    (4, "stage_white_grey", "None", "narrator",
     "The next time you make a request or share a number, finish the period cleanly and keep your mouth closed while the other person thinks.",
     [
         ("closeup_reaction", "thinking_scratch", "closeup", "lock", "HOLD THE LINE"),
         ("contrast_verdict", "talking_explain", "center", "if_then", "PERIOD VS CAVEAT"),
     ]),

    (4, "stage_white_grey", "None", "narrator",
     "Drop words like just, quickly, sorry, and honestly—each tiny cushion trims confidence off an otherwise strong point.",
     [
         ("big_stat", "pointing_chart", "left", "stop", "CUT CUSHIONS"),
         ("full_scene_action", "frantic_typing", "left", "email", "CLEAN SENTENCE"),
     ]),

    (4, "stage_white_tan", "None", "narrator",
     "Yes, those first three seconds will feel slightly tense inside your own head—that mild tension is proof the room is actually processing your point.",
     [
         ("simple_chart", "pointing_chart", "left", "recovery_bar", "WORTH THE TENSION"),
         ("full_scene_action", "talking_explain", "left", "office", "PROCESSING"),
     ]),

    (4, "stage_white_tan", "None", "quote",
     "Once I stopped adding three extra excuses after saying no, people suddenly stopped pushing back on my boundaries.",
     [
         ("closeup_reaction", "talking_explain", "closeup", "check", "CLEAR NO"),
         ("giant_metaphor", "talking_explain", "left", "lock", "STRONG BOUNDARY"),
     ]),

    (4, "stage_white_green", "ding", "narrator",
     "Shift number three is steering with one precision question instead of delivering a five-minute defensive speech.",
     [
         ("big_stat", "pointing_chart", "left", "question", "1 QUESTION"),
         ("contrast_verdict", "talking_explain", "center", "if_then", "SPEECH VS ASK"),
     ]),

    (4, "stage_white_grey", "None", "narrator",
     "Instead of explaining twenty reasons why your timeline works, ask one calm question: which piece feels riskiest from your side?",
     [
         ("full_scene_action", "talking_explain", "left", "desk", "ASK THE ROOM"),
         ("closeup_reaction", "thinking_scratch", "closeup", "mirror", "SHIFT FOCUS"),
     ]),

    (4, "stage_white_tan", "None", "narrator",
     "When you ask a clean open question, the loudest person in the room suddenly has to justify their claim using real facts instead of volume.",
     [
         ("contrast_verdict", "pointing_chart", "center", "myth_vs_fix", "VOLUME VS FACTS"),
         ("full_scene_action", "talking_explain", "left", "office", "REAL PROOF"),
     ]),

    (4, "stage_space_navy", "None", "narrator",
     "Whoever asks the sharpest question controls the frame of the entire conversation while spending a fraction of the vocal energy.",
     [
         ("giant_metaphor", "talking_explain", "left", "spotlight", "OWN THE FRAME"),
         ("simple_chart", "pointing_chart", "left", "bar_compare", "10% EFFORT"),
     ]),

    (4, "stage_space_navy", "None", "narrator",
     "Even in casual social rooms or coffee chats, slowing your pace by twenty percent signals warmth and quiet self-assurance without saying more.",
     [
         ("full_scene_action", "talking_explain", "left", "coffee", "20% SLOWER"),
         ("closeup_reaction", "talking_explain", "closeup", "smile", "WARM POISE"),
         ("big_stat", "talking_explain", "left", "check", "QUIET WARMTH"),
     ]),

    (4, "stage_white_grey", "None", "narrator",
     "The real skill is never disappearing into the background—it is speaking with enough stillness that every sentence lands like it was meant to stay.",
     [
         ("simple_chart", "pointing_chart", "left", "cue_chart", "STILLNESS"),
         ("giant_metaphor", "talking_explain", "left", "spotlight", "STAYING POWER"),
     ]),

    (4, "stage_space_navy", "thud", "narrator",
     "Put all three together and the paradox vanishes: the quietest person commands the room because scarcity, emotional steadiness, and clear framing beat nervous noise every time.",
     [
         ("big_stat", "talking_explain", "left", "check", "RESTRAINT WINS"),
         ("contrast_verdict", "talking_explain", "center", "if_then", "NOISE VS POWER"),
         ("giant_metaphor", "talking_explain", "left", "spotlight", "CALM AUTHORITY"),
     ]),

    (4, "stage_white_grey", "None", "narrator",
     "You do not need a louder voice or a fake tough persona—you just need the confidence to leave three quiet seconds untouched.",
     [
         ("full_scene_action", "walking_in", "left", "office", "3 QUIET SECONDS"),
         ("closeup_reaction", "talking_explain", "closeup", "smile", "STEADY POISE"),
     ]),

    # --- Session Bridge ---
    (4, "stage_space_navy", "whoosh", "narrator",
     "Of course, staying that calm in high-stakes rooms takes real prefrontal energy—and if your mental battery is already fried by 5 PM, even one small task feels impossible.",
     [
         ("giant_metaphor", "slumped_exhausted", "left", "battery", "PREFRONTAL FUEL"),
         ("full_scene_action", "frantic_typing", "left", "clock_5pm", "5 PM FREEZE"),
     ]),

    (4, "stage_space_navy", "ding", "narrator",
     "Watch this next video on The Curiosity Catalogue to see why tiny tasks paralyze a tired brain at 5 PM—and the sixty-second reset that breaks the freeze.",
     [
         ("big_stat", "pointing_chart", "left", "clock", "60-SEC RESET"),
         ("contrast_verdict", "talking_explain", "center", "if_then", "WATCH NEXT"),
     ]),
]

UK_PATTERNS = [
    (r"\bbehaviour\b", "behavior"),
    (r"\brealise\b", "realize"),
    (r"\bcolour\b", "color"),
    (r"\bgrey\b", "gray"),
    (r"\banalyse\b", "analyze"),
    (r"\bcentre\b", "center"),
    (r"\bprogramme\b", "program"),
    (r"\bdefence\b", "defense"),
    (r"\bkilometres?\b", "miles"),
]


def check_us_localization(text: str) -> list[str]:
    hits: list[str] = []
    for pat, repl in UK_PATTERNS:
        if re.search(pat, text, flags=re.I):
            hits.append(f"{pat} -> {repl}")
    return hits


def main() -> None:
    sentences_out = []
    beats_out = []
    total_words = 0
    uk_hits = []
    beat_id = 1
    prev_layout: str | None = None

    for s_idx, (act, stage, sfx, speaker, text, visuals) in enumerate(SENTENCES, start=1):
        words = len(text.split())
        total_words += words
        hits = check_us_localization(text)
        for _, _, _, _, lbl in visuals:
            hits.extend(check_us_localization(lbl))
        if hits:
            uk_hits.append((s_idx, hits))

        sent_obj = {
            "sentence_id": s_idx,
            "act": act,
            "stage": stage,
            "sfx": None if sfx == "None" else sfx,
            "speaker": speaker,
            "text": text,
            "word_count": words,
            "beat_ids": [],
        }
        for v_i, (layout, action, framing, prop_type, label) in enumerate(visuals):
            if layout == prev_layout:
                raise ValueError(f"Consecutive duplicate layout {layout!r} at beat {beat_id} (sentence {s_idx})")
            prev_layout = layout
            beat_sfx = (None if sfx == "None" else sfx) if v_i == 0 else None
            beats_out.append({
                "beat_id": beat_id,
                "sentence_id": s_idx,
                "part_index": v_i,
                "part_total": len(visuals),
                "act": act,
                "stage": stage,
                "speaker": speaker,
                "layout": layout,
                "action": action,
                "framing": framing,
                "prop_type": prop_type,
                "label": label,
                "text": text,
                "scene_svg": f"scenes/beat_{beat_id:04d}_f1.svg",
                "sfx": beat_sfx,
            })
            sent_obj["beat_ids"].append(beat_id)
            beat_id += 1
        sentences_out.append(sent_obj)

    payload = {
        "slug": "quietest-person-in-the-room",
        "channel": "The Curiosity Catalogue",
        "title": "Why 1 Silent Pause Commands Any Room",
        "sentence_count": len(sentences_out),
        "visual_beat_count": len(beats_out),
        "total_words": total_words,
        "uk_spelling_hits": uk_hits,
        "sentences": sentences_out,
        "beats": beats_out,
    }
    (PROJECT_DIR / "script.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    lines = ["# Why 1 Silent Pause Commands Any Room — Multi-Voice Script & 6-Layout Storyboard\n"]
    cur_act = 0
    for s in sentences_out:
        if s["act"] != cur_act:
            cur_act = s["act"]
            lines.append(f"\n## ACT {cur_act}\n")
        cues = " -> ".join(
            f"[{b['layout']} | {b['stage']} | {b['action']} | {b['prop_type']} '{b['label']}']"
            for b in beats_out
            if b["sentence_id"] == s["sentence_id"]
        )
        lines.append(f"[ON SCREEN: {cues}] ({s['speaker']})")
        lines.append(f"{s['text']}\n")
    (PROJECT_DIR / "script.md").write_text("\n".join(lines), encoding="utf-8")

    # Estimate runtime at ~145 WPM + standard pauses + act/reveal padding
    est_total_sec = (total_words / 145.0) * 60.0 + (len(sentences_out) - 1) * 0.28 + 3 * 0.65 + 16 * 0.45
    print(f"Sentences: {len(sentences_out)}, Beats: {len(beats_out)}, Words: {total_words}")
    print(f"Est Runtime: {est_total_sec/60:.2f} min ({est_total_sec / len(beats_out):.2f}s/beat)")
    print("Layouts:", Counter(b["layout"] for b in beats_out))
    print("Actions:", Counter(b["action"] for b in beats_out))
    print("Speakers:", Counter(s["speaker"] for s in sentences_out))
    print("UK hits:", uk_hits)


if __name__ == "__main__":
    main()
