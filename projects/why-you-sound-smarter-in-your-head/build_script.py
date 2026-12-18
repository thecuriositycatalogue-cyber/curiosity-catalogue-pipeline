#!/usr/bin/env python3
"""Generate US-localized, multi-voice, 6-layout 30 fps script.json for 'Why You Sound Smarter in Your Head'."""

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
    # ACT 1: THE HEAD-TO-MOUTH BOTTLENECK (~0:00 - 2:15)
    # =========================================================================
    (1, "stage_white_grey", "thud", "narrator",
     "You rehearsed a sharp point in your head for 20 minutes—then forgot a word you learned in 4th grade.",
     [
         ("full_scene_action", "thinking_scratch", "left", "desk", "20 MINUTES"),
         ("closeup_reaction", "shocked_recoil", "closeup", "alarm", "4TH GRADE WORD"),
         ("giant_metaphor", "slumped_exhausted", "left", "lock", "MIND BLANK"),
     ]),

    (1, "stage_white_grey", "whoosh", "narrator",
     "It is 10:15 AM on a Tuesday, and you just had the clearest idea of the entire meeting.",
     [
         ("big_stat", "talking_explain", "left", "clock", "10:15 AM"),
         ("full_scene_action", "walking_in", "left", "office_desk", "SHARP IDEA"),
     ]),

    (1, "stage_white_tan", "None", "narrator",
     "Inside your head, every point connects cleanly—like a neat blueprint already laid out on a desk.",
     [
         ("simple_chart", "pointing_chart", "left", "bar_chart", "CRYSTAL CLEAR"),
         ("closeup_reaction", "talking_explain", "closeup", "brain", "IN YOUR HEAD"),
     ]),

    (1, "stage_space_navy", "ding", "narrator",
     "Then someone asks what you think, your heart jumps, and out comes a tangled loop of filler words and half-finished sentences.",
     [
         ("giant_metaphor", "frantic_typing", "left", "bucket", "TANGLED LOOP"),
         ("contrast_verdict", "slumped_exhausted", "center", "if_then", "HEAD VS MOUTH"),
     ]),

    (1, "stage_space_navy", "thud", "narrator",
     "Here's why that happens: your brain is not missing intelligence—your thought-to-speech pipeline is hitting a real biological bottleneck.",
     [
         ("big_stat", "talking_explain", "left", "brain", "NOT STUPID"),
         ("full_scene_action", "pointing_chart", "left", "laptop", "THE BOTTLENECK"),
     ]),

    (1, "stage_white_grey", "whoosh", "quote",
     "Wait—I literally explained this perfectly in the shower this morning, so why did I freeze the second everyone looked at me?",
     [
         ("closeup_reaction", "thinking_scratch", "closeup", "question", "WHY FREEZE?"),
         ("contrast_verdict", "talking_explain", "center", "myth_vs_fix", "SHOWER VS ROOM"),
     ]),

    (1, "stage_white_grey", "None", "narrator",
     "It happens in job interviews across America, on client Zoom calls, and even when telling a simple story at dinner.",
     [
         ("full_scene_action", "frantic_typing", "left", "laptop", "ZOOM CALLS"),
         ("big_stat", "slumped_exhausted", "left", "email", "EVERY ROOM"),
     ]),

    (1, "stage_white_tan", "None", "narrator",
     "Right after the call ends, the exact sentence you meant to say suddenly pops into your head—crystal clear and five minutes too late.",
     [
         ("closeup_reaction", "shocked_recoil", "closeup", "clock", "5 MIN LATE"),
         ("simple_chart", "pointing_chart", "left", "spike_curve", "DELAYED RECALL"),
     ]),

    (1, "stage_white_tan", "None", "narrator",
     "And because you replay that awkward clip all afternoon, you start assuming you are just bad at thinking on your feet.",
     [
         ("giant_metaphor", "slumped_exhausted", "left", "shadow", "SELF-DOUBT"),
         ("full_scene_action", "slumped_exhausted", "left", "desk", "REPLAY LOOP"),
     ]),

    (1, "stage_white_grey", "scratch", "narrator",
     "You feel drained and frustrated because everyone praises smooth talkers as smarter—even when you understood the problem better than they did.",
     [
         ("closeup_reaction", "slumped_exhausted", "closeup", "coffee", "DRAINED"),
         ("contrast_verdict", "talking_explain", "center", "if_then", "LOUD VS CLEAR"),
     ]),

    (1, "stage_space_navy", "None", "narrator",
     "Think about how unfair that mismatch feels: your thoughts run in parallel like a full movie, while speech forces everything through a single-file line.",
     [
         ("simple_chart", "pointing_chart", "left", "timeline", "PARALLEL VS 1-BY-1"),
         ("giant_metaphor", "thinking_scratch", "left", "wall", "SINGLE FILE"),
     ]),

    (1, "stage_space_navy", "None", "narrator",
     "You can picture five connected ideas at once in your mind, yet your mouth can only push out one syllable at a time.",
     [
         ("big_stat", "talking_explain", "left", "brain", "5 IDEAS AT ONCE"),
         ("full_scene_action", "pointing_chart", "left", "desk", "1 SYLLABLE"),
     ]),

    (1, "stage_white_grey", "None", "narrator",
     "When those five ideas collide at the exit door, even smart, well-prepared people ramble, stall, or lose the word completely.",
     [
         ("closeup_reaction", "frantic_typing", "closeup", "alarm", "EXIT JAM"),
         ("giant_metaphor", "slumped_exhausted", "left", "bucket", "OVERFLOW"),
     ]),

    (1, "stage_white_grey", "None", "quote",
     "Funny enough, I can write a five-paragraph email that sounds brilliant, then completely blank when someone asks me the exact same question live.",
     [
         ("contrast_verdict", "talking_explain", "center", "myth_vs_fix", "EMAIL VS LIVE"),
         ("full_scene_action", "frantic_typing", "left", "email", "EDIT BUTTON"),
     ]),

    (1, "stage_white_tan", "ding", "narrator",
     "Writing gives you a backspace key and time to reorder thoughts; live speech forces your brain to build the track while the train is moving.",
     [
         ("big_stat", "talking_explain", "left", "laptop", "NO BACKSPACE"),
         ("simple_chart", "pointing_chart", "left", "curve", "LIVE SPEED"),
     ]),

    (1, "stage_white_grey", "None", "narrator",
     "To see exactly where your crisp thoughts get scrambled, we need to look inside the brain's real speech assembly line.",
     [
         ("full_scene_action", "walking_in", "left", "brain", "ASSEMBLY LINE"),
         ("closeup_reaction", "thinking_scratch", "closeup", "card", "STEP BY STEP"),
     ]),

    # =========================================================================
    # ACT 2: LEVELT'S PIPELINE & THE TIP-OF-THE-TONGUE STALL (~2:15 - 4:45)
    # =========================================================================
    (2, "stage_space_navy", "whoosh", "narrator",
     "Psycholinguist Willem Levelt, founding director of the Max Planck Institute for Psycholinguistics, mapped how thoughts actually turn into spoken words.",
     [
         ("big_stat", "pointing_chart", "left", "brain", "LEVELT MODEL"),
         ("full_scene_action", "talking_explain", "left", "desk", "MAX PLANCK"),
     ]),

    (2, "stage_space_navy", "None", "researcher",
     "In Levelt's model, every spoken sentence passes through four distinct stages: Conceptualizer, Formulator, Articulator, and a live Self-Monitor.",
     [
         ("simple_chart", "pointing_chart", "left", "timeline", "4 STAGES"),
         ("big_stat", "talking_explain", "left", "card", "LIVE PIPELINE"),
     ]),

    (2, "stage_white_grey", "None", "narrator",
     "Stage one is the Conceptualizer, where your brain decides what point it wants to make before a single word even exists.",
     [
         ("full_scene_action", "thinking_scratch", "left", "brain", "1. CONCEPT"),
         ("closeup_reaction", "talking_explain", "closeup", "card", "PURE IDEA"),
     ]),

    (2, "stage_white_grey", "None", "narrator",
     "Stage two is the Formulator, which translates that fuzzy idea into grammar, word choices, and exact sound sequences.",
     [
         ("simple_chart", "pointing_chart", "left", "bar_chart", "2. FORMULATE"),
         ("giant_metaphor", "frantic_typing", "left", "lock", "TRANSLATION"),
     ]),

    (2, "stage_white_tan", "None", "narrator",
     "Stage three is the Articulator, coordinating your lungs, tongue, jaw, and vocal cords to physically shape each sound.",
     [
         ("full_scene_action", "talking_explain", "left", "desk", "3. ARTICULATE"),
         ("big_stat", "pointing_chart", "left", "spark", "MOTOR PLAN"),
     ]),

    (2, "stage_white_tan", "None", "narrator",
     "And stage four is the Self-Monitor, an internal listener scanning your words in real time for mistakes or awkward phrasing.",
     [
         ("closeup_reaction", "shocked_recoil", "closeup", "alarm", "4. MONITOR"),
         ("contrast_verdict", "talking_explain", "center", "if_then", "SPEAK VS JUDGE"),
     ]),

    (2, "stage_white_grey", "thud", "narrator",
     "The truth is, your best ideas usually do not fail in stage one—they stall inside stage two.",
     [
         ("big_stat", "pointing_chart", "left", "lock", "STAGE 2 STALL"),
         ("giant_metaphor", "slumped_exhausted", "left", "wall", "BOTTLENECK"),
     ]),

    (2, "stage_white_grey", "None", "narrator",
     "That exact glitch was famously proven by Roger Brown and David McNeill in their 1966 study of the tip-of-the-tongue phenomenon.",
     [
         ("big_stat", "talking_explain", "left", "clock", "1966 STUDY"),
         ("full_scene_action", "pointing_chart", "left", "card", "BROWN & MCNEILL"),
     ]),

    (2, "stage_space_navy", "None", "researcher",
     "When a word gets stuck on the tip of your tongue, you often know its meaning, its first letter, and how many syllables it has—you just cannot pull up its sound.",
     [
         ("simple_chart", "pointing_chart", "left", "bar_chart", "MEANING INTACT"),
         ("closeup_reaction", "thinking_scratch", "closeup", "brain", "SOUND MISSING"),
     ]),

    (2, "stage_space_navy", "None", "narrator",
     "That proves word retrieval happens in two steps: first your brain grabs the meaning node, then it tries to light up the exact sound blueprint.",
     [
         ("contrast_verdict", "talking_explain", "center", "if_then", "MEANING VS SOUND"),
         ("full_scene_action", "pointing_chart", "left", "desk", "TWO-STEP LOCK"),
     ]),

    (2, "stage_white_grey", "scratch", "narrator",
     "Worse yet, similar-sounding wrong words—called interlopers—rush into the gap and physically crowd out the real word you want.",
     [
         ("giant_metaphor", "shocked_recoil", "left", "shadow", "INTERLOPERS"),
         ("closeup_reaction", "frantic_typing", "closeup", "alarm", "CROWDED OUT"),
     ]),

    (2, "stage_white_grey", "None", "narrator",
     "So the harder you panic and dig for that one perfect fancy word, the louder those wrong words echo inside your head.",
     [
         ("simple_chart", "pointing_chart", "left", "spike_curve", "PANIC LOOP"),
         ("full_scene_action", "slumped_exhausted", "left", "desk", "STUCK SEARCH"),
     ]),

    (2, "stage_white_tan", "ding", "narrator",
     "That is also why switching from a complex label to plain words unlocks the sentence instantly—you bypass the jammed sound lookup.",
     [
         ("contrast_verdict", "talking_explain", "center", "myth_vs_fix", "FANCY VS PLAIN"),
         ("big_stat", "talking_explain", "left", "spark", "FAST BYPASS"),
     ]),

    (2, "stage_white_tan", "None", "narrator",
     "Still, a stuck word only explains half the mess—what causes the rambling, filler words, and sudden blanking when stakes rise?",
     [
         ("closeup_reaction", "thinking_scratch", "closeup", "question", "HALF THE STORY"),
         ("full_scene_action", "walking_in", "left", "laptop", "NEXT LAYER"),
     ]),

    # =========================================================================
    # ACT 3: WORKING MEMORY, FILLER WORDS & SELF-MONITORING (~4:45 - 7:15)
    # =========================================================================
    (3, "stage_space_navy", "whoosh", "narrator",
     "In 1956, Harvard psychologist George Miller published one of cognitive science's most famous limits: working memory only holds about seven items, plus or minus two.",
     [
         ("big_stat", "pointing_chart", "left", "brain", "7 ± 2 ITEMS"),
         ("simple_chart", "pointing_chart", "left", "bar_chart", "MILLER 1956"),
     ]),

    (3, "stage_space_navy", "None", "narrator",
     "Imagine trying to speak while juggling your main point, three side caveats, your boss's reaction, and your own inner critic all at once.",
     [
         ("giant_metaphor", "frantic_typing", "left", "bucket", "MEMORY FULL"),
         ("closeup_reaction", "slumped_exhausted", "closeup", "sweat", "TOO MANY TABS"),
     ]),

    (3, "stage_white_grey", "None", "narrator",
     "Your working memory buffer hits capacity immediately, and speech quality drops the same way a laptop lags with forty open browser tabs.",
     [
         ("full_scene_action", "frantic_typing", "left", "laptop", "40 OPEN TABS"),
         ("simple_chart", "pointing_chart", "left", "ram", "RAM OVERLOAD"),
     ]),

    (3, "stage_white_grey", "None", "narrator",
     "Psycholinguists even found a real neural cost in your fronto-temporal language network: the inferior frontal gyrus and anterior cingulate cortex work overtime to suppress competing thoughts.",
     [
         ("big_stat", "pointing_chart", "left", "brain", "CONFLICT LOAD"),
         ("closeup_reaction", "thinking_scratch", "closeup", "card", "IFG & ACC"),
     ]),

    (3, "stage_white_tan", "None", "narrator",
     "Under pressure, your stage-four Self-Monitor cranks up the alarm, constantly interrupting stage two before you even finish building the clause.",
     [
         ("giant_metaphor", "shocked_recoil", "left", "alarm", "INNER CRITIC"),
         ("contrast_verdict", "slumped_exhausted", "center", "if_then", "EDIT MID-SENTENCE"),
     ]),

    (3, "stage_white_tan", "None", "quote",
     "Wait—is that sentence sounding smart enough? Should I add one more disclaimer before they jump in?",
     [
         ("closeup_reaction", "frantic_typing", "closeup", "question", "MID-SPEECH EDIT"),
         ("full_scene_action", "slumped_exhausted", "left", "desk", "OVER-CHECKING"),
     ]),

    (3, "stage_white_grey", "ding", "narrator",
     "And that is where filler words enter—not as laziness, but as real-time traffic signals managed by your brain.",
     [
         ("contrast_verdict", "talking_explain", "center", "myth_vs_fix", "NOISE VS SIGNAL"),
         ("big_stat", "talking_explain", "left", "spark", "UH & UM"),
     ]),

    (3, "stage_white_grey", "None", "researcher",
     "Psycholinguistic research by Herbert Clark and Jean Fox Tree revealed that 'uh' and 'um' actually signal two different lengths of planning delay.",
     [
         ("simple_chart", "pointing_chart", "left", "bar_chart", "CLARK & FOX TREE"),
         ("big_stat", "pointing_chart", "left", "clock", "2 SIGNALS"),
     ]),

    (3, "stage_space_navy", "None", "narrator",
     "'Uh' marks a short stall while your brain grabs a single word; 'um' marks a longer stall while you reorganize the entire sentence.",
     [
         ("contrast_verdict", "talking_explain", "center", "if_then", "UH VS UM"),
         ("full_scene_action", "pointing_chart", "left", "card", "HOLD THE FLOOR"),
     ]),

    (3, "stage_space_navy", "None", "narrator",
     "Turns out, those little stalls act like a brake pedal saying: hold on, I am still building the thought—do not interrupt yet.",
     [
         ("giant_metaphor", "thinking_scratch", "left", "lock", "BRAKE PEDAL"),
         ("closeup_reaction", "talking_explain", "closeup", "brain", "PLANNING TIME"),
     ]),

    (3, "stage_white_grey", "None", "narrator",
     "When you feel rushed and refuse to slow down, your mouth outruns your planning stage—and articulatory precision blurs.",
     [
         ("simple_chart", "pointing_chart", "left", "spike_curve", "MOUTH TOO FAST"),
         ("full_scene_action", "frantic_typing", "left", "laptop", "RUSHED SPEECH"),
     ]),

    (3, "stage_white_grey", "scratch", "narrator",
     "The twist is ironic: trying to look instantly sharp by speaking nonstop actually creates the exact cognitive traffic jam that makes you sound unsure.",
     [
         ("contrast_verdict", "slumped_exhausted", "center", "myth_vs_fix", "SPEED TRAP"),
         ("big_stat", "slumped_exhausted", "left", "alarm", "TRAFFIC JAM"),
     ]),

    (3, "stage_white_tan", "None", "narrator",
     "Meanwhile, articulate speakers rarely own bigger vocabularies—they simply package fewer loose pieces inside working memory at once.",
     [
         ("full_scene_action", "talking_explain", "left", "desk", "PACKAGING"),
         ("simple_chart", "pointing_chart", "left", "bar_chart", "FEWER PIECES"),
     ]),

    (3, "stage_white_tan", "None", "narrator",
     "George Miller called that habit chunking: grouping scattered facts into clean, memorable bundles so both your brain and the listener can breathe.",
     [
         ("big_stat", "pointing_chart", "left", "stack", "CHUNKING"),
         ("closeup_reaction", "talking_explain", "closeup", "spark", "LIGHTER LOAD"),
     ]),

    # =========================================================================
    # ACT 4: THE 3-STEP ARTICULATION RESET (~7:15 - 9:15)
    # =========================================================================
    (4, "stage_white_grey", "thud", "narrator",
     "So you do not need to memorize a thesaurus to sound sharp out loud—you just need three simple upgrades that unclog stage two.",
     [
         ("big_stat", "talking_explain", "left", "card", "3 UPGRADES"),
         ("contrast_verdict", "talking_explain", "center", "myth_vs_fix", "VOCAB VS FLOW"),
     ]),

    (4, "stage_white_grey", "ding", "narrator",
     "Upgrade one uses Barbara Minto's Pyramid Principle, built at McKinsey to beat working-memory overload: lead with your bottom-line point first.",
     [
         ("giant_metaphor", "pointing_chart", "left", "stack", "POINT FIRST"),
         ("full_scene_action", "talking_explain", "left", "desk", "MINTO PYRAMID"),
     ]),

    (4, "stage_white_tan", "None", "narrator",
     "Most people build up to the answer through five minutes of backstory, forcing their own brain to juggle every detail until the end.",
     [
         ("simple_chart", "pointing_chart", "left", "bar_chart", "BACKSTORY FIRST"),
         ("closeup_reaction", "slumped_exhausted", "closeup", "sweat", "OVERLOAD"),
     ]),

    (4, "stage_white_tan", "None", "narrator",
     "When you drop the headline sentence in the first five seconds, both you and the room lock onto one anchor—and your supporting points fall neatly beneath it.",
     [
         ("big_stat", "pointing_chart", "left", "clock", "FIRST 5 SEC"),
         ("contrast_verdict", "talking_explain", "center", "if_then", "ANCHOR FIRST"),
     ]),

    (4, "stage_space_navy", "ding", "narrator",
     "Upgrade two is replacing mid-sentence filler loops with a clean half-second silent pause right at the end of a thought.",
     [
         ("full_scene_action", "thinking_scratch", "left", "clock", "0.5s PAUSE"),
         ("closeup_reaction", "talking_explain", "closeup", "brain", "RESET BUFFER"),
     ]),

    (4, "stage_space_navy", "None", "narrator",
     "That tiny pause lets your Conceptualizer queue the next chunk cleanly, cutting 'uh' and 'um' without starving your brain for planning time.",
     [
         ("simple_chart", "pointing_chart", "left", "recovery", "CLEAN QUEUE"),
         ("big_stat", "talking_explain", "left", "spark", "ZERO RUSH"),
     ]),

    (4, "stage_white_grey", "ding", "narrator",
     "Upgrade three is the plain-word bypass: the second a fancy word stalls on the tip of your tongue, drop it and describe what it does instead.",
     [
         ("contrast_verdict", "talking_explain", "center", "myth_vs_fix", "BYPASS RULE"),
         ("full_scene_action", "walking_in", "left", "card", "PLAIN WORDS"),
     ]),

    (4, "stage_white_grey", "None", "narrator",
     "Because listeners judge clarity far more than vocabulary size, a crisp eight-word sentence always beats a jammed thirty-word performance.",
     [
         ("big_stat", "pointing_chart", "left", "stack", "8 WORDS"),
         ("simple_chart", "pointing_chart", "left", "bar_chart", "CLARITY WINS"),
     ]),

    (4, "stage_white_tan", "None", "narrator",
     "And right before a big call, lower your inner Self-Monitor's volume by practicing one simple thirty-second summary out loud—not ten scripted pages.",
     [
         ("full_scene_action", "talking_explain", "left", "laptop", "30s OUT LOUD"),
         ("closeup_reaction", "talking_explain", "closeup", "coffee", "LIGHT PREP"),
     ]),

    (4, "stage_white_tan", "None", "narrator",
     "Speaking one summary out loud warms up stage two and stage three together, turning silent ideas into ready-to-fire motor patterns.",
     [
         ("simple_chart", "pointing_chart", "left", "curve", "STAGE 2 + 3"),
         ("big_stat", "pointing_chart", "left", "spark", "READY TO FIRE"),
     ]),

    (4, "stage_space_navy", "thud", "narrator",
     "Next time a sharp thought turns messy the second you speak, remember: nothing is wrong with your intelligence.",
     [
         ("giant_metaphor", "talking_explain", "left", "brain", "BRAIN ≠ MOUTH"),
         ("closeup_reaction", "talking_explain", "closeup", "spark", "NOT BROKEN"),
     ]),

    (4, "stage_space_navy", "None", "narrator",
     "Your mind just runs in wide parallel while speech travels single-file—anchor the headline, pause half a second, and keep the words plain.",
     [
         ("contrast_verdict", "talking_explain", "center", "if_then", "HEADLINE + PAUSE"),
         ("full_scene_action", "walking_in", "left", "desk", "OWN YOUR VOICE"),
     ]),

    (4, "stage_white_grey", "whoosh", "narrator",
     "And if you want to understand why your brain goes quiet when the room stares back, watch our breakdown on the psychology of the silent pause next.",
     [
         ("big_stat", "pointing_chart", "left", "clock", "WATCH NEXT"),
         ("full_scene_action", "talking_explain", "left", "laptop", "SILENT PAUSE"),
     ]),
]

UK_BANLIST = [
    r"\bcolour\b", r"\bbehaviour\b", r"\bfavourite\b", r"\brealise\b",
    r"\borganise\b", r"\banalyse\b", r"\bprogramme\b", r"\bcentre\b",
    r"\bpractise\b", r"\bflat\b", r"\bmotorway\b", r"\bqueueing\b",
    r"\bwhilst\b", r"\bamongst\b", r"\bmaths\b",
]


def check_us_localization(text: str) -> list[str]:
    hits = []
    for pat in UK_BANLIST:
        if re.search(pat, text, flags=re.IGNORECASE):
            hits.append(pat)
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
        "slug": "why-you-sound-smarter-in-your-head",
        "channel": "The Curiosity Catalogue",
        "title": "Why You Sound Smarter in Your Head",
        "sentence_count": len(sentences_out),
        "visual_beat_count": len(beats_out),
        "total_words": total_words,
        "uk_spelling_hits": uk_hits,
        "sentences": sentences_out,
        "beats": beats_out,
    }
    (PROJECT_DIR / "script.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    lines = ["# Why You Sound Smarter in Your Head — Multi-Voice Script & 6-Layout Storyboard\n"]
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

    est_total_sec = (total_words / 145.0) * 60.0 + (len(sentences_out) - 1) * 0.28 + 3 * 0.65 + 12 * 0.45
    print(f"Sentences: {len(sentences_out)}, Beats: {len(beats_out)}, Words: {total_words}")
    print(f"Est Runtime: {est_total_sec/60:.2f} min ({est_total_sec / len(beats_out):.2f}s/beat)")
    print("Layouts:", Counter(b["layout"] for b in beats_out))
    print("Actions:", Counter(b["action"] for b in beats_out))
    print("Speakers:", Counter(s["speaker"] for s in sentences_out))
    print("UK hits:", uk_hits)


if __name__ == "__main__":
    main()
