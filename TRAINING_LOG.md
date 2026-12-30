# Training log

Every training run so far, failed ones included. Short engineering tests of a few iterations are left out. Runs 1 to 12 were logged afterwards from saved logs and policies.

**How to read it**

- An **iteration** is one policy update. A run that says "from X" began with X's networks.
- **Landed** uses the independent scorer in `src/events.py`: tail strike, airtime, both feet back on, one second of riding away. Runs 1 to 3 only practised riding, so they cannot score.
- **Never fell** is stricter. It counts attempts still on the board when the recording ends.
- **Shake** is how fast the joints move in the last second, in rad/s, when the robot should be standing still. Lower is better.
- Clips are in `runs/progress/`, which is not in Git. Every clip shows the same starting position, so they can be compared directly.

## Runs

Times are on the Mac's clock, 2026-12-29. "Mac" means its processor with 64 to 96 simulated robots. "Adroit" means part of an A100 with 1,024.

| # | Run | Started | Where | Length | Goal | What happened |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `ride_wm` | 03:04 | Mac | 237 it, 8 min | Just ride. World model | Stopped early to fix how the saved policy is averaged |
| 2 | `ride_ppo` | 03:09 | Mac | 218 it, 11 min | Just ride. PPO, the fallback method | Learned to ride for about 2 s. Not needed later |
| 3 | `ride2` | 03:12 | Mac | 363 it, 14 min | Run 1 again with the fix | Stayed on for all 10 test starts at iterations 130 and 222, then got worse (4 of 10 at the end) |
| 4 | `ollie1` | 03:14 | Mac | 311 it, 13 min | Easy ollie, from scratch | Struck the tail and lifted the nose, but never left the ground. The reward paid for a raised nose |
| 5 | `ollie2` | 03:27 | Mac | 118 it, 5 min | From 4. Reward now needs air under the whole board | First air |
| 6 | `ollie3` | 03:32 | Mac | 193 it, 8 min | From 5. Bonus for a tail strike on time | First landings. Often fell soon after |
| 7 | `mac_long` | 03:40 | Mac | 185 it, 24 min | From 6. Three more seconds of riding away | Got worse, then recovered. Too slow, so training moved to Adroit |
| 8 | `big_easy` | 03:44 | Adroit | 740 it, 16 min | Easy ollie from scratch, larger networks | Learned nothing. A compiler bug made every policy update invalid |
| 9 | `small_easy` | 03:59 | Adroit | 769 it, 16 min | From 6. Bug fixed | Landed 10 of 10 by the end, but turned 20 to 40 degrees |
| 10 | `full_a` | 04:03 | Adroit | 1,315 it, 24 min | From 9. Full-height ollie | Landed 10 of 10 at full height, still turning. The shake settled in here: none at iteration 712, strong from 946 on |
| 11 | `straight` | 04:15 | Adroit | 3,038 it, 60 min | From 10. Senses its own heading, and turning costs more | Rode away straight |
| 12 | `cue` | 04:28 | Adroit | 2,560 it, 49 min | From 11. Waits for a cue, rougher starts | First demo policy (iteration 2282). 100/100 normal and 99/100 disturbed starts. Shakes |
| 13 | `calm_mac` | 13:54 | Mac | 30 it, 3 min | From 12. Commands that change quickly cost 10x more while riding | Failed. Forgot how to balance within 10 iterations. Too few robots, and the optimizer restarted cold |
| 14 | `calm_05` | 13:58 | Adroit | 120+ it, 5 min | From 12 with its optimizer state. Same 10x penalty | Failed. Invalid gradients from the first check, so it drifted instead of learning. Cause not found |
| 15 | `calm_20` | 13:58 | Adroit | 2,932 it, 40 min | From 12 with its optimizer state. Penalty 40x | Shake gone by iteration 2870. After 3107 the front foot began to bounce for 30 to 40 ms after landing, so scored landings fell from 10 to as low as 0 of 10. It never fell off |
| 16 | `calm_05b` | 14:03 | Adroit | 2,844 it, 40 min | Run 14 again, unchanged | Shake gone by iteration 4247. Shook while waiting for the cue, which the 10-start test did not measure then. Landings slipped to 7 to 9 of 10 late in the run |
| 17 | `plant_a` | 14:47 | Adroit | 2,075 it, 30 min | From the end of 15, to repair the bounce. A foot that lifts when it should be planted now costs reward | Failed. Stuck at 1 to 9 of 20 landings |
| 18 | `plant_b` | 14:47 | Adroit | 2,114 it, 30 min | From 12, with the 40x penalty and the planted-foot cost | **Current demo policy** (iteration 2874). Calm, 197/200 normal and 193/200 disturbed starts. Landings slipped to about 10 of 20 later in the run |
| 19 | `tre_scratch` | 17:10 | Adroit | 9,054 it, 111 min | **First tre flip training.** Everything from scratch. World model learns alone for 700 iterations, and 35% of robots also make large, varied leg changes | **First learned tre flips.** Best policy, iteration 8,695, lands 54 of 60 practice starts. Scores swing a lot between saves. Iteration 5,402 scored 19 of 20, but only 31 of 60 on more starts |
| 20 | `tre_from_ollie` | 17:10 | Adroit | 8,962 it, 111 min | Same, but the policy starts from the end of run 18, which can already ride | Learned faster at first, then about level with run 19. Best on practice starts was iteration 6,974, with 50 of 60 |
| 21 | `both` | 18:30 | Adroit | 13,446 it, 115 min | **One policy for both tricks.** From run 19 at about iteration 6,230. Half the robots practise the ollie, half the tre flip | **First policy that does both.** From iteration 4,565 on, ollies scored 15 to 20 of 20. Tre flips swung between 4 and 17 of 20. Best tre flip save, iteration 6,364, landed 29 of 40 practice starts |
| 22 | `steady` | 19:52 | Adroit | 18,645 it, 115 min | From run 21 at about iteration 9,400, to stop its tre flip swinging between saves. Steps 4x smaller, a longer average, and two thirds of the robots on the tre flip | Did not help the score. Balance after a tre flip improved, with 20 of 20 still up in many saves, but tre flips stayed at 4 to 13 of 20 and ollies slipped from 20 to as low as 7. Every missed ollie in 120 practice starts was a "missed catch". See the note on foot skips below |
| 23 | `both_skips` | 21:40 | Adroit | up to 115 min | From the end of run 21, same settings. Training now feels short foot skips | Still running. After 41 minutes ollies scored 19 or 20 of 20 in all eight saves. Tre flips rose from 4 to between 12 and 18 of 20. On 60 fresh practice starts, iteration 16,482 landed 60 ollies and 54 tre flips. Run 21's best save landed 60 and 48 on the same starts |
| 24 | `steady_skips` | 21:49 | Adroit | up to 115 min | From the end of run 22, same settings. Training now feels short foot skips | Still running. After 31 minutes ollies recovered from 11 to 20 of 20, but tre flips stayed at 2 to 7 of 20 |
| 25 | `stand_up` | 22:58 | Adroit | about 86 min | From run 23 at about 76 minutes, with a new copied landing the owner approved: absorb, then stand up into the riding stance. Both feet are also asked to stay down once they land, and a board that nearly stops costs reward | Stopped early by the owner's decision. It learned to stand up within 6 minutes, and the hips settled at 1 degree of tilt instead of 8. But tre flips swung between 10 and 18 of 20 over its 16 scored saves, ending at 16 and 17. That is the same swinging as runs 21 and 23, which use the same large steps. Ollies stayed at 20 of 20 |
| 26 | `stand_steady` | 23:36 | Adroit | 35,981 it, 115 min | The new landing again, but from run 24 with its small steps, longer average and two thirds of the robots on the tre flip | **First policy that passed the full test on both tricks**, iteration 29,589. From 41 minutes on, every scored save but one landed 20 of 20 on both tricks |
| 27 | `sturdy` | 01:44 on 2026-12-30 | Adroit | 42,120 it, 79 of 115 min | From the end of run 26. Random shoves on the chest, about one every 4 s, and a tre flip clip that waits 2.4 s first | **Shoves worked.** All 15 scored saves landed 20 of 20 on both tricks, and disturbed tre flips rose from 82 to 96 of 100 on practice starts. Stopped early to free its GPU for the stairs |
| 28 | `down_a` | 02:41 | Adroit, 2,048 robots | about 3,650 it, 58 min | **Stairs begin.** From run 27, with eight target motions: both tricks on flat ground and down 1, 2 and 3 stairs. The world model and critic start untrained, because they now also see the stairs | Lost both flat tricks when the policy began to move, then relearned ollies: 10, 8, 7 and 6 of 10 on flat, 1, 2 and 3 stairs. It never got the tre flip back. Stopped |
| 29 | `big_a` | 02:50 | Prime, RTX Pro 6000 | 99 it | The same with 8,192 robots, small policy steps and a critic trained first | Stopped. Every GPU call took ten times longer to start on that machine than on Adroit, so the bigger GPU was mostly idle |
| 30 | `down_b` | 03:03 | Adroit, 2,048 robots | about 1,250 it, 22 min | Run 27's policy with run 28's world model and critic, and small policy steps | Landed 7 of 10 tre flips down one stair after 12 minutes. Replaced by run 32, which has the timing fix |
| 31 | `big_b` | 03:08 | Prime, RTX Pro 6000 | about 200 it | As run 30, with 4,096 robots | Stopped with the slow machine |
| 32 | `down_c` | 03:25 | Adroit, 2,048 robots | 1,500 it, 27 min | As run 30, with its world model. Attempts are no longer ended for being 50 ms early or late in the air, and the policy is held to its old behaviour on flat ground | Flat ground stayed at 10 of 10. Reached 8, 5 and 3 of 10 ollies and 5, 0 and 0 tre flips down 1, 2 and 3 stairs. Stopped for the faster roll-in |
| 33 | `big_c` | 03:24 | Prime, H100 | 733 it, 26 min | As run 32, with 8,192 robots and batches four times larger | First tre flips down two and three stairs, 1 of 10 each. Most misses came down on the last step, because the robot rolled in too slowly. Stopped for the faster roll-in |
| 34 | `down_d` | 03:47 | Adroit, 2,048 robots | 560 it, 12 min | From run 32, with more practice on the hardest stairs | Stopped for the faster roll-in |
| 35 | `big_d` | 03:51 | Prime, H100 | 712 it, 25 min | From run 33. Rolls in at 2.3, 2.8 and 3.5 m/s instead of 1.9, 2.3 and 2.7, pops 6 cm closer to the edge, and an attempt now ends when the board touches a step | **Every ollie worked within 7 minutes**: 10, 10, 9 and 10 of 10 on flat, 1, 2 and 3 stairs. Tre flips reached 9, 10, 10 and 6 of 10. With waits and shoves tre flips were still at about two thirds, so run 38 polishes them |
| 36 | `down_e` | 03:52 | Adroit, 2,048 robots | about 1,400 it, 25 min | The same changes, from run 32 | Ollies 10 of 10 everywhere and tre flips 8, 10, 9 and 6 of 10. Stopped to make room for run 39 |
| 37 | `down_f` | 03:53 | Adroit, 2,048 robots | 2,960 it, 48 min | As run 36, with smaller steps, a longer average and random shoves | First to land 10 of 10 tre flips down three stairs, but its three-stair ollies swung between 2 and 10 of 10. Stopped |
| 38 | `big_e` | 04:16 | Prime, H100 | 700 it, 24 min | The polish. From run 35, with small steps, a longer average, a shove about every 4 s, most of the practice on tre flips, and a stronger pull toward `sturdy` on flat ground | Ollies 10 of 10 everywhere in every save. Tre flips 9 to 10 of 10 on flat and one stair, 6 to 10 on two, 4 to 7 on three. Continued as run 40 |
| 39 | `down_g` | 04:18 | Adroit, 2,048 robots | 1,200 it, 23 min | The same polish, from run 37 | The same picture. In the full test it landed 199 of 200 ollies and 50 of 50 flat tre flips, but stair tre flips fell short after a wait: their target motion had only 0.26 s of waiting in it. Continued as runs 41 and 42 |
| 40 | `big_f` | 04:40 | Prime, H100 | 715 it, 26 min | From run 38. The stair motions now wait up to 2 s before the cue, and the policy is held to `sturdy`'s stance while it waits | Full test on practice starts at iteration 455: 200 of 200 ollies, 50 of 50 flat tre flips, and 47, 49 and 33 of 50 tre flips down 1, 2 and 3 stairs. Continued as run 43 |
| 41 | `down_h` | 04:42 | Adroit, 2,048 robots | about 4,800 it, 76 min | The same, from run 39 | Matches `sturdy` on flat ground, and lands 299 of 300 undisturbed ollies down stairs. Undisturbed tre flips settled at about 95, 87 and 70 of 100 down 1, 2 and 3 stairs. Stopped for the corrected plan |
| 42 | `down_i` | 04:42 | Adroit, 2,048 robots | about 1,250 it, 24 min | As run 41, with half the step size and a longer average | Slower than run 41 at the same age and no steadier. Stopped |
| 43 | `big_g` | 05:06 | Prime, H100 | 553 it, 20 min | From run 40, with 2.5 times larger steps and 8 of every 22 robots on the three-stair tre flip | **Larger steps made it worse.** Tre flips went from 10, 9, 10 and 7 of 10 to 10, 8, 6 and 6. Stopped |
| 44 | `down_j` | 05:06 | Adroit, 2,048 robots | about 1,050 it, 20 min | The same idea, from run 41, with twice the step size | The same: 10, 9, 8 and 5 of 10. Stopped |
| 45 | `big_h` | 05:26 | Prime, H100 | about 750 it, 34 min | From run 40 again, back to small steps. Two policy updates per round instead of one, three for the world model instead of five, at half its step size, and fewer random leg changes | About the same place: 95, 90, 91 and 74 of 100 tre flips on flat, 1, 2 and 3 stairs. Stopped for the corrected plan |
| 47 | `big_i` | 06:01 | Prime, H100 | about 420 it, 17 min | From run 45, with the corrected fall: no pay for pressing on a falling board, less leg stretch, and both feet planned on at touchdown | Same scores as before. It still stomped the board down at up to 5 m/s, so taking away the reward for contact was not enough. Stopped |
| 48 | `down_l` | 06:03 | Adroit, 2,048 robots | about 650 it, 16 min | The same, from run 46 | The same. Stopped |
| 49 | `big_j` | 06:22 | Prime, H100 | 638 it, 29 min | From run 47. Pushing body and board apart faster than 1 m/s while falling now costs reward. The plan peaks at 0.9 m/s | Learned more slowly than run 50 from a worse start: 15 and 11 of 20 tre flips down two and three stairs. Stopped |
| 51 | `big_k` | 06:49 | Prime, H100 | 0 it | Meant to continue run 50 on the H100 | Never started: a stalled upload finished late and overwrote its starting file. The free Adroit runs were ahead by then, so the machine was deleted instead |
| 52 | `down_n` | 06:53 | Adroit, 2,048 robots | 1,740 it, 36 min | From run 46, with the corrected fall, the kick cost and run 46's small steps | While it relearned the landing, undisturbed tre flips down three stairs fell from about 85 to 57 of 100, then began to recover. The idea is sound but needs more hours. Stopped when the goal was met |
| 53 | `down_o` | 07:22 | Adroit, 2,048 robots | 160 it, 7 min | Run 46 continued with exactly its own code and motions | Stopped when the goal was met |
| 50 | `down_m` | 06:23 | Adroit, 2,048 robots | about 1,400 it, 31 min | The same, from run 48 | 97 of 100 tre flips down two stairs at iteration 453, and the stomp eased from 2.1 to 1.6 m/s. Then it swung back to 11 of 20. Its steps were three times larger than run 46's. Stopped |
| 46 | `down_k` | 05:27 | Adroit, 2,048 robots | 5,681 it, 115 min | The same from run 41, with half the policy's step size | **The best run, and the final policy, at iteration 5,009.** It kept improving slowly for over 80 minutes, then levelled off. See the [official stairs test](#official-stairs-test) |

**Read the scores in rows 19 to 24 with care.** They use the old scorer, rule 1. An audit on 2026-12-29 found it too strict at two instants and too lenient afterwards. See [Is the judging sound?](#is-the-judging-sound) Much of the swing between saves comes from that, and runs 22 and 24 are better than their scores suggest.

**The same runs under rule 2.** Tre flips landed out of 20, one number per save, in order. Re-scored on 2026-12-29.

| Run | Tre flips landed |
| --- | --- |
| `both` | 8, 9, 11, 9, 4, 5, 4, 13, 15, 13, 14, 13, 14, 9, 13, 7, 13, 14, 14, 14, 17, 14, 17 |
| `steady` | 5, 9, 12, 17, 16, 17, 16, 18, 17, 17, 16, 17, 15, 17, 18, 15, 12, 18, 19, 17, 17, 16, 20 |
| `both_skips` | 15, 16, 16, 13, 19, 14, 18, 20, 18, 18, 18, 20, 18, 16, 15, 17, 20, 19, 9, 16 |
| `steady_skips` | 19, 17, 16, 17, 17, 18, 19, 19, 20, 19, 19, 20, 19, 20, 20, 19, 20, 20 |

Run 24, `steady_skips`, is the best and steadiest, which rule 1 hid completely. Small steps and a longer average did stop the swinging. Ollies are 20 of 20 in every save of runs 22 to 24.

**Foot skips.** The scorer checks both feet at one instant, 0.1 s after touchdown. In runs 21 and 22 a foot often left the deck for only 6 to 10 ms around then. Training marked a foot as planted if it touched at any moment in a 20 ms step, so it could not see these skips and never paid for them. It now uses the share of the step that each foot is on the board. The scoring rule has not changed. About half of the missed catches checked were gaps under 5 ms, which the scorer ignores everywhere except at that instant.

Runs 19 and 20 paused at about iteration 1,410, after 15 minutes. Most of their policy updates since iteration 700 had been lost to invalid gradients: the check for how far the board is off course took the square root of a number that rounding can push just below zero. Fixed, tested, and both resumed from where they stopped.

The owner approved the tre flip motion on 2026-12-29 before run 19 started. It is saved in `assets/tre_plan.npz`, and `python -m src.tre_plan` replays it through the scorer.

## Is the judging sound?

The owner asked for this check on 2026-12-29. It covers 270 recorded attempts by eight saved policies, of which 180 were tre flips. `python -m src.train.audit policy.pt ...` repeats the reward part.

**The scorer.** The owner approved the proposed rule on 2026-12-29, and it now judges everything. In the table of saved policies, rule 1 is the old scorer and rule 2 the new one.

| Check | Finding |
| --- | --- |
| Wrong rotation | Fair. In all 16 cases the board flipped only 176 to 307 of 360 degrees and the robot came off |
| Missed catch | Too strict. It reads one physics step, 0.1 s after touchdown. Everywhere else the scorer forgives gaps under 50 ms |
| Stopped rolling | Too strict. One physics step under 0.05 m/s fails the attempt. In all 34 cases the board was slow for only 2 to 44 ms at a time, and 33 robots were still riding at the end |
| Falling later | Too lenient. It stops looking 1.1 s after touchdown. Ten landings that passed the first second fell between 1.3 and 2.8 s |
| Holding the board | Not checked. A knee or hand on the board would pass. No recorded landing did it |

Halving the physics step changed the best policy from 25 to 17 of 30 under rule 1, and every new miss was one of the two strict checks. Under rule 2 it landed 29 and 30.

Rule 2 forgives any lapse under 50 ms, watches for 2.5 s instead of 1 s, and fails a landing that holds the board. Landed out of 30:

| Policy | Rule 1 | Rule 2 |
| --- | --- | --- |
| `both` 6,364, tre flip | 21 | 13 |
| `both` 7,563, tre flip | 10 | 25 |
| `steady` 14,176, tre flip | 9 | 25 |
| `both_skips` 16,090, tre flip | 17 | 23 |
| `both_skips` 16,482, tre flip | 25 | 29 |
| `steady_skips` 20,861, tre flip | 5 | 28 |
| `steady` 15,831, ollie | 14 | 30 |
| `both` 13,446, ollie | 28 | 30 |
| `both_skips` 16,482, ollie | 30 | 30 |
| Demo ollie, 60 normal starts | 60 of 60 | 60 of 60 |
| Demo ollie, 60 disturbed starts | 56 of 60 | 59 of 60 |

**The reward**

- **The copied motion has a flaw.** In the approved tre flip the front foot touches down, hops off from 17 to 75 ms after landing, then slaps down and slows the board to 0.13 m/s. Training copied that. A clean tre flip was paid more than a jolted one only 38% of the time.
- **Fixed for run 25.** A foot must stay down once it lands, and a slow board costs reward. On the same recordings a clean tre flip is now paid more than a fall 99% of the time, a hopping foot 94% and a jolted board 75%. No policy has trained on this yet.
- **Falls and wrong rotations were always paid correctly.**
- **The learned model imagines reward correctly.** Over 16 steps around landing, imagined and real reward correlate at 0.94 or better.
- **A test was checking a broken motion.** The planned tre flip is a blind replay and does not land in MuJoCo 3.11, which training uses. The file that training copies was made in 4.2 and is correct. The tests now use that file, and `src.tre_plan` refuses to write a plan that does not land.
- **The two MuJoCo versions differ slightly.** Under rule 2 the best policy lands 29 of 30 in the scoring version and 25 of 30 in the training version.

### Standing up after the tre flip

The owner asked for more stable landings on 2026-12-29. The main cause was the copied motion, not the reward. The search that found it only had to survive one second, so after landing it sinks into a deep backward lean, with the knees bent 50 degrees more than the riding stance and the torso leaning 27 degrees, and holds that.

The new version is the same until both feet are flat, 0.14 s after touchdown. Then it fades over one second into the riding stance that the ollie uses. The feet stay within 10 mm of where they landed, the hips go from 20 degrees of tilt to upright, and the hardest-working joint needs 13% of its strength to hold the last pose instead of 20%. `python -m src.tre_plan --out runs/m5/ref/tre_stand.npz` writes it.

The owner watched it beside the old one and approved it for training on 2026-12-29. The best policy so far falls in 29 of 30 attempts if it is simply given this new target, because it never trained on it. It was learned in the first minutes of training all the same.

On 60 fresh practice starts per trick, with the scorer of rule 2. Disturbed means sensor noise and changed friction, trucks, board mass and motors, without shoves:

| Policy | Ollie | Ollie, disturbed | Tre flip | Tre flip, disturbed |
| --- | --- | --- | --- | --- |
| `steady_skips` 27,569, old landing | 60 | 60 | 59 | 50 |
| `stand_steady` 29,589, new landing | 60 | 60 | 60 | 56 |
| `stand_steady` 30,003, new landing | 60 | 60 | 59 | 56 |

The full test adds a random wait of up to 4 s before the cue, and in the disturbed attempts one shove of 20 to 40 N for 0.1 s. On practice starts, `stand_steady` 30,840 landed 39 of 40 normal tre flips and 36 of 40 disturbed ones. It had only trained on holding that stance for about half a second.

### Official test

`stand_steady` 29,589 was chosen from five saves on practice starts 0 to 199, where it landed 96 of 100 normal and 82 of 100 disturbed tre flips. The official test used starts 400 to 599, which had no part in any choice. Every attempt waits up to 4 s for the cue, and every disturbed one also gets a shove.

| Trick | Normal | Disturbed |
| --- | --- | --- |
| Ollie | 100 of 100 | 98 of 100 |
| Tre flip | 99 of 100 | 82 of 100 |

One normal tre flip that passed fell more than 2.5 s after landing. The disturbed misses follow the shoves, which training had never included, so run 27 practises them.

## Stairs

On 2026-12-30 the owner asked for both tricks down one, two and three stairs, from the same policy. Steps are 17.8 cm high and 28 cm deep, a common size for real stairs. The robot is about three quarters of an adult's height, so to it they are bigger.

**What the policy is told.** The same kinds of things as before: its own joints, its motion sensor, and the motion it should be doing. Each number of stairs has its own target motion, so it knows how long to expect to be in the air. It is not told where the stairs are, how fast it is rolling, or where its board is. Whoever gives the cue watches the board and calls it so that the pop lands near the edge, within 6 cm either way.

**How it is judged.** Rule 2, plus three things. The pop is measured from the platform, so rolling off is not a pop. The rear wheels must still be on the platform when the board leaves it. Nothing may touch a step after that.

*A rule that changed.* The first version failed any pop where the middle of the board was past the edge. That is stricter than skating: the rear wheels are 20 cm behind the middle, and popping with the nose over the drop is normal. The target motion itself was only 45 ms from failing it. Scores of runs 28, 30 and 32 up to 03:27 use the old version, which failed about 1 in 10 attempts. The owner approved the stairs rules, as they are now, on 2026-12-30.

**Before any stairs training**, `sturdy` landed 7 of 10 ollies down one stair, only from the changed instructions. It landed nothing else.

**What was in the way**

| Problem | How it showed | Fix |
| --- | --- | --- |
| The critic started untrained and misled a good policy | Both flat tricks fell from 10 to 0 of 10 within 90 updates | Train the critic alone first, and take smaller policy steps |
| Learning stairs could wear away flat ground | Flat ollies fell from 10 to 6 of 10 | Keep the policy close to its old behaviour on flat ground. It has stayed at 10 of 10 |
| Training ended attempts for being slightly early or late in the air | The board falls at 3 m/s here, so 50 ms is 15 cm. Even a perfect trick 40 ms late down three stairs was stopped before it could land | Allow for 50 ms while falling |
| It came down on the last step | 6 or more of every 10 misses. The tail strike costs about 0.5 m/s, which nobody notices on flat ground | Roll in faster and pop closer to the edge |
| The robot kicked its board toward the ground | Training paid for foot contact while everything was falling, which a foot can only get by pushing. It landed with straight legs and its feet 5 to 11 cm above the deck, at 3 m/s | While falling, being close to the deck is enough. The planned leg stretch is smaller and steady |
| The plan let the feet be off at touchdown | The flat plan has a short hop just after it lands, and the stairs version copied it onto the hard landing | Both feet are planned on from touchdown |
| Training did not mind a brushed step | It counted attempts as finished that the scorer failed | Touching a step now ends the attempt |

**Choosing the roll-in.** The same policy, `big_c` 459, never retrained, 10 attempts each:

| Roll-in, m/s | Pop at | Ollie 1, 2, 3 | Tre flip 1, 2, 3 | Total of 60 |
| --- | --- | --- | --- | --- |
| 1.9, 2.3, 2.7 | 12 cm before the edge | 8, 3, 0 | 2, 1, 0 | 14 |
| 1.9, 2.3, 2.7 | 6 cm before | 9, 8, 0 | 3, 1, 0 | 21 |
| 1.9, 2.3, 2.7 | at the edge | 9, 8, 2 | 4, 1, 0 | 24 |
| 2.3, 2.8, 3.3 | 12 cm before | 10, 9, 2 | 9, 0, 0 | 30 |
| 2.3, 2.8, 3.3 | 6 cm before | 10, 9, 3 | 9, 1, 0 | 32 |
| 2.3, 2.8, 3.3 | at the edge | 10, 9, 2 | 9, 1, 0 | 31 |
| 2.7, 3.3, 3.8 | 12 cm before | 8, 5, 5 | 5, 1, 0 | 24 |
| 2.7, 3.3, 3.8 | 6 cm before | 8, 5, 5 | 5, 1, 0 | 24 |
| 2.7, 3.3, 3.8 | at the edge | 9, 5, 5 | 5, 1, 0 | 25 |

Runs from 35 on roll in at 2.3, 2.8 and 3.5 m/s and pop 6 cm before the edge.

**Waiting matters too.** The full test waits up to 4 s before the cue. `big_d` 467 landed 30 of 31 flat tre flips after waiting less than 1 s, and 23 of 33 after 3 s or more, because the robot drifts out of the stance that the trick starts from.

**Quick scores flatter the big tre flips.** The scores of 10 or 20 in the table of saved policies always use the same first starts, and those are easy ones. `down_h` 3,250 landed 10 of 10 tre flips down two stairs there, but 78 of 100 from fresh starts, which agrees with 75 of 100 in the full test. Policies are therefore chosen only on the full test. After the waiting practice, success no longer depends on how long it waits. The misses share no single cause either: 57% land when it rolls in slowest, 73 to 93% otherwise, and other differences in the start matter less.

**Cost.** Two spot machines on the COS597 account, 02:46 to 07:04 on 2026-12-30, $12.22 of the $30 cap. No storage was rented and both were deleted. The larger batches helped early: every ollie worked within 40 minutes of the first H100 run. Later the free Adroit runs, with a quarter of the robots and smaller steps, did better.

**Small steps win at the end.** Four runs tried policy steps of 1.5e-4 to 2.5e-4 on a policy that was nearly there, and all of them swung or got worse. Run 46, with two steps of 5e-5 per round, kept improving for over 80 minutes.

**Reward audit.** On ollies down stairs, touching a step is paid less than a clean landing 90 to 98% of the time, and a fall 98 to 100%. For tre flips every one of 116 falls was paid less than every clean landing. The audit flagged two blind spots, but only between landings that differ by a few milliseconds of foot contact, far below the 50 ms that the scorer forgives.

### Choosing the stairs policy

Five saves of `down_k` took the full test on practice starts 0 to 199, 100 attempts in each of the 16 groups. The last column is its weakest group, undisturbed and disturbed.

| Save | Undisturbed, of 800 | Disturbed, of 800 | Weakest |
| --- | --- | --- | --- |
| 3,710 | 778 | 687 | 89, 67 |
| 4,490 | 776 | 706 | 86, 72 |
| **5,009** | 777 | 708 | 89, 77 |
| 5,279 | 766 | 705 | 84, 75 |
| 5,681 | 776 | 705 | 84, 65 |

### Official stairs test

2026-12-30, `down_k` 5,009, on starts 600 to 799. No policy had been scored on them and they had no part in any choice. Every attempt waits up to 4 s for the cue. Every disturbed one also has noisy sensors, changed friction, trucks and motors, and one shove of 20 to 40 N. Down stairs the cue may put the pop up to 6 cm early or late.

| Landed of 100 | Flat | 1 stair | 2 stairs | 3 stairs |
| --- | --- | --- | --- | --- |
| Ollie | 100 | 100 | 99 | 97 |
| Tre flip | 98 | 92 | 98 | 94 |
| Ollie, disturbed | 97 | 99 | 93 | 90 |
| Tre flip, disturbed | 87 | 73 | 86 | 82 |

All but one of the 1,485 that landed were still riding 5 s later. The commonest miss is losing the board while absorbing the landing. Disturbed tre flips down one stair are the weakest group: 11 of the 27 misses there never touched the tail to the ground, which the scorer requires.

**What still isn't right.** The robot stomps its board down in the air as it does on flat ground, so it meets the ground with straighter legs than planned. Runs 47 to 50 and 52 started to undo that, but it takes more training than there was time for. The policy also depends on someone giving the cue at the right place, because it cannot sense the edge.

**How much practice.** About 17 days in the simulator and 2.6 years in the world model's predictions, counting every run this policy descends from. The stairs were 5.3 days and 0.65 years of that.

### Every scored stairs policy

Landed on flat ground and down 1, 2 and 3 stairs, in that order. These quick scores always use the same easy starts, so read them for trends only. `Of` is the number of attempts per trick. Scores before 03:27 use the stricter edge rule.

| # | Run | Iteration | Minutes | Of | Ollies | Tre flips |
| --- | --- | --- | --- | --- | --- | --- |
| 28 | `down_a` | 400 | 9 | 10 | 10 7 0 0 | 10 0 0 0 |
| 28 | `down_a` | 790 | 14 | 10 | 0 0 0 0 | 0 0 0 0 |
| 28 | `down_a` | 1125 | 19 | 10 | 4 5 0 0 | 0 0 0 0 |
| 28 | `down_a` | 1463 | 24 | 10 | 4 2 1 0 | 0 0 0 0 |
| 28 | `down_a` | 1800 | 29 | 10 | 7 0 3 0 | 0 0 0 0 |
| 28 | `down_a` | 2136 | 34 | 10 | 6 1 2 1 | 0 0 0 0 |
| 28 | `down_a` | 2467 | 39 | 10 | 9 6 5 1 | 0 0 0 0 |
| 28 | `down_a` | 2786 | 44 | 10 | 8 6 4 3 | 0 0 0 0 |
| 28 | `down_a` | 3105 | 49 | 10 | 8 9 8 3 | 0 0 0 0 |
| 28 | `down_a` | 3424 | 54 | 10 | 10 8 7 6 | 0 0 0 0 |
| 29 | `big_a` | 1 | 7 | 10 | 10 7 0 0 | 10 0 0 0 |
| 29 | `big_a` | 21 | 7 | 10 | 10 7 0 0 | 10 0 0 0 |
| 30 | `down_b` | 267 | 7 | 10 | 10 6 0 0 | 10 0 0 0 |
| 30 | `down_b` | 586 | 12 | 10 | 6 2 0 0 | 5 7 0 0 |
| 30 | `down_b` | 919 | 17 | 10 | 8 5 0 0 | 3 3 0 0 |
| 31 | `big_b` | 91 | 8 | 10 | 10 6 0 0 | 10 0 0 0 |
| 32 | `down_c` | 215 | 7 | 10 | 9 7 2 0 | 7 0 0 0 |
| 32 | `down_c` | 531 | 12 | 10 | 10 8 3 3 | 10 5 0 0 |
| 32 | `down_c` | 848 | 17 | 10 | 10 7 4 4 | 10 4 0 0 |
| 32 | `down_c` | 1176 | 22 | 10 | 10 8 5 3 | 10 5 0 0 |
| 33 | `big_c` | 298 | 12 | 10 | 10 7 2 1 | 9 0 0 0 |
| 33 | `big_c` | 459 | 18 | 10 | 10 8 3 0 | 10 2 1 0 |
| 33 | `big_c` | 617 | 22 | 10 | 10 8 5 3 | 8 4 1 1 |
| 34 | `down_d` | 216 | 7 | 10 | 10 7 4 3 | 7 4 0 0 |
| 35 | `big_d` | 181 | 7 | 10 | 10 10 9 10 | 9 7 4 1 |
| 35 | `big_d` | 327 | 12 | 10 | 10 10 10 9 | 9 10 8 3 |
| 35 | `big_d` | 467 | 17 | 10 | 10 10 10 10 | 9 10 10 6 |
| 35 | `big_d` | 613 | 22 | 10 | 10 10 10 9 | 9 9 7 5 |
| 36 | `down_e` | 220 | 7 | 10 | 10 10 10 8 | 6 2 3 2 |
| 36 | `down_e` | 549 | 12 | 10 | 10 10 9 9 | 8 9 5 3 |
| 36 | `down_e` | 866 | 17 | 10 | 10 10 10 7 | 7 8 7 3 |
| 36 | `down_e` | 1182 | 22 | 10 | 10 10 10 10 | 8 10 9 6 |
| 37 | `down_f` | 219 | 7 | 10 | 10 10 10 10 | 10 9 7 2 |
| 37 | `down_f` | 556 | 12 | 10 | 10 10 10 7 | 9 10 7 4 |
| 37 | `down_f` | 895 | 17 | 10 | 10 10 9 9 | 9 10 10 8 |
| 37 | `down_f` | 1233 | 22 | 10 | 10 10 10 7 | 10 10 9 5 |
| 37 | `down_f` | 1571 | 27 | 10 | 10 10 10 4 | 9 9 5 8 |
| 37 | `down_f` | 1906 | 32 | 10 | 10 10 10 2 | 9 10 10 10 |
| 37 | `down_f` | 2245 | 37 | 10 | 10 10 10 5 | 9 10 10 9 |
| 37 | `down_f` | 2582 | 42 | 10 | 10 10 10 5 | 10 9 8 8 |
| 38 | `big_e` | 181 | 7 | 10 | 10 10 10 10 | 10 10 9 4 |
| 38 | `big_e` | 330 | 12 | 10 | 10 10 10 10 | 9 10 6 5 |
| 38 | `big_e` | 481 | 17 | 10 | 10 10 10 10 | 10 10 10 7 |
| 38 | `big_e` | 630 | 22 | 10 | 10 10 10 10 | 9 10 6 6 |
| 39 | `down_g` | 190 | 7 | 10 | 10 10 10 10 | 10 9 8 8 |
| 39 | `down_g` | 504 | 12 | 10 | 10 10 10 10 | 10 10 5 9 |
| 39 | `down_g` | 818 | 17 | 10 | 10 10 10 10 | 10 10 9 7 |
| 39 | `down_g` | 1132 | 22 | 10 | 10 10 10 10 | 10 10 9 5 |
| 40 | `big_f` | 167 | 7 | 10 | 10 10 10 10 | 6 9 9 7 |
| 40 | `big_f` | 307 | 12 | 10 | 10 10 10 10 | 10 8 9 8 |
| 40 | `big_f` | 455 | 17 | 10 | 10 10 10 10 | 10 8 9 5 |
| 40 | `big_f` | 601 | 22 | 10 | 10 9 10 10 | 9 9 8 5 |
| 41 | `down_h` | 214 | 7 | 10 | 10 10 10 9 | 10 9 8 8 |
| 41 | `down_h` | 552 | 12 | 10 | 10 10 10 9 | 9 10 7 9 |
| 41 | `down_h` | 888 | 17 | 10 | 10 10 10 10 | 10 9 9 6 |
| 41 | `down_h` | 1223 | 22 | 10 | 10 10 10 10 | 8 10 7 7 |
| 41 | `down_h` | 1561 | 27 | 10 | 10 10 10 10 | 10 10 7 10 |
| 41 | `down_h` | 1899 | 32 | 10 | 10 10 10 10 | 10 10 8 8 |
| 41 | `down_h` | 2237 | 37 | 10 | 10 10 10 10 | 10 10 8 8 |
| 41 | `down_h` | 2573 | 42 | 10 | 10 10 10 10 | 9 9 8 8 |
| 41 | `down_h` | 2912 | 47 | 10 | 10 10 10 10 | 10 10 8 7 |
| 41 | `down_h` | 3250 | 52 | 10 | 10 10 10 10 | 10 10 10 9 |
| 41 | `down_h` | 3586 | 57 | 10 | 10 10 10 10 | 9 10 10 7 |
| 41 | `down_h` | 3924 | 62 | 10 | 10 10 10 10 | 10 10 8 7 |
| 41 | `down_h` | 4261 | 67 | 10 | 10 10 10 10 | 10 9 9 10 |
| 41 | `down_h` | 4597 | 72 | 10 | 10 10 10 10 | 10 10 10 9 |
| 41 | `down_h` | 4935 | 77 | 10 | 10 10 10 10 | 9 9 10 9 |
| 42 | `down_i` | 193 | 7 | 10 | 10 10 10 10 | 10 9 9 6 |
| 42 | `down_i` | 505 | 12 | 10 | 10 10 10 10 | 10 8 10 5 |
| 42 | `down_i` | 818 | 17 | 10 | 10 10 10 9 | 10 9 7 6 |
| 42 | `down_i` | 1131 | 22 | 10 | 10 10 10 10 | 10 10 5 7 |
| 43 | `big_g` | 158 | 7 | 10 | 10 10 10 10 | 10 9 10 7 |
| 43 | `big_g` | 309 | 12 | 10 | 10 10 10 10 | 7 7 7 7 |
| 43 | `big_g` | 446 | 17 | 10 | 10 10 10 10 | 10 8 6 6 |
| 44 | `down_j` | 182 | 7 | 10 | 10 10 9 10 | 9 8 9 7 |
| 44 | `down_j` | 498 | 12 | 10 | 10 10 10 8 | 10 8 7 6 |
| 44 | `down_j` | 818 | 17 | 10 | 10 10 10 9 | 10 9 8 5 |
| 45 | `big_h` | 140 | 7 | 20 | 20 20 20 20 | 19 17 13 6 |
| 45 | `big_h` | 263 | 12 | 20 | 20 20 20 20 | 20 17 16 8 |
| 45 | `big_h` | 385 | 17 | 20 | 20 20 20 20 | 20 18 19 16 |
| 45 | `big_h` | 498 | 22 | 20 | 20 20 20 20 | 18 18 17 15 |
| 45 | `big_h` | 610 | 27 | 20 | 20 20 20 20 | 18 18 17 16 |
| 45 | `big_h` | 733 | 32 | 20 | 20 20 20 20 | 17 18 15 10 |
| 46 | `down_k` | 153 | 7 | 20 | 20 20 19 20 | 20 19 19 18 |
| 46 | `down_k` | 404 | 12 | 20 | 20 20 20 19 | 20 18 19 15 |
| 46 | `down_k` | 655 | 17 | 20 | 20 20 20 19 | 20 20 18 15 |
| 46 | `down_k` | 905 | 22 | 20 | 20 20 20 19 | 20 19 16 15 |
| 46 | `down_k` | 1156 | 27 | 20 | 20 20 20 19 | 20 18 16 14 |
| 46 | `down_k` | 1407 | 32 | 20 | 20 20 20 19 | 20 18 15 13 |
| 46 | `down_k` | 1660 | 37 | 20 | 20 20 20 20 | 20 19 18 12 |
| 46 | `down_k` | 1913 | 42 | 20 | 20 20 20 19 | 20 17 18 14 |
| 46 | `down_k` | 2167 | 47 | 20 | 20 20 20 20 | 19 20 18 14 |
| 46 | `down_k` | 2425 | 52 | 20 | 20 20 20 20 | 20 20 18 16 |
| 46 | `down_k` | 2680 | 57 | 20 | 20 20 20 20 | 19 20 17 17 |
| 46 | `down_k` | 2936 | 62 | 20 | 20 20 20 20 | 20 20 18 16 |
| 46 | `down_k` | 3194 | 67 | 20 | 20 20 20 20 | 20 20 19 19 |
| 46 | `down_k` | 3451 | 72 | 20 | 20 20 20 18 | 20 20 20 20 |
| 46 | `down_k` | 3710 | 78 | 20 | 20 20 20 19 | 20 20 20 18 |
| 46 | `down_k` | 3969 | 82 | 20 | 20 20 20 19 | 20 19 20 19 |
| 46 | `down_k` | 4227 | 88 | 20 | 20 20 20 19 | 19 20 19 17 |
| 46 | `down_k` | 4490 | 92 | 20 | 20 20 20 20 | 19 19 18 19 |
| 46 | `down_k` | 4750 | 98 | 20 | 20 20 20 20 | 19 19 19 18 |
| 46 | `down_k` | 5009 | 102 | 20 | 20 20 20 20 | 20 19 18 18 |
| 46 | `down_k` | 5279 | 108 | 20 | 20 20 20 19 | 20 18 18 19 |
| 46 | `down_k` | 5549 | 113 | 20 | 20 20 20 19 | 20 18 18 14 |
| 46 | `down_k` | 5681 | 115 | 20 | 20 20 20 19 | 20 18 18 18 |
| 47 | `big_i` | 148 | 7 | 20 | 20 20 20 20 | 20 18 15 9 |
| 47 | `big_i` | 262 | 12 | 20 | 20 20 20 20 | 19 18 14 8 |
| 47 | `big_i` | 376 | 17 | 20 | 20 20 20 18 | 20 17 17 16 |
| 48 | `down_l` | 178 | 7 | 20 | 20 20 19 20 | 20 19 16 13 |
| 48 | `down_l` | 446 | 12 | 20 | 20 20 20 20 | 20 20 14 14 |
| 48 | `down_l` | 711 | 17 | 20 | 20 20 20 19 | 20 18 16 14 |
| 49 | `big_j` | 165 | 7 | 20 | 20 20 20 20 | 19 18 18 14 |
| 49 | `big_j` | 274 | 12 | 20 | 20 20 20 19 | 19 18 12 11 |
| 49 | `big_j` | 381 | 17 | 20 | 20 20 20 18 | 20 18 15 11 |
| 49 | `big_j` | 488 | 22 | 20 | 20 20 19 20 | 20 18 14 15 |
| 49 | `big_j` | 602 | 27 | 20 | 20 20 20 20 | 18 18 18 15 |
| 50 | `down_m` | 187 | 7 | 20 | 20 20 20 19 | 20 18 19 19 |
| 50 | `down_m` | 453 | 12 | 20 | 20 20 20 18 | 19 20 18 14 |
| 50 | `down_m` | 718 | 17 | 20 | 20 20 19 18 | 20 18 17 14 |
| 50 | `down_m` | 984 | 22 | 20 | 20 20 20 18 | 19 19 13 14 |
| 50 | `down_m` | 1251 | 27 | 20 | 20 20 20 17 | 19 19 11 11 |
| 52 | `down_n` | 187 | 7 | 20 | 20 20 20 19 | 20 18 18 20 |
| 52 | `down_n` | 454 | 12 | 20 | 20 20 20 20 | 20 20 19 18 |
| 52 | `down_n` | 720 | 17 | 20 | 20 20 20 19 | 20 18 17 14 |
| 52 | `down_n` | 985 | 22 | 20 | 20 20 20 20 | 19 19 18 16 |
| 52 | `down_n` | 1253 | 27 | 20 | 20 20 19 20 | 20 17 17 17 |
| 52 | `down_n` | 1522 | 32 | 20 | 20 20 20 18 | 20 20 18 19 |

## Tre flip, before any training

2026-12-29. No policy has been trained for the tre flip. This is the search for a motion worth copying. **One simulated attempt lands an official tre flip.** It is a planned motion, not a trained policy. Files are in `runs/m5/search/`, with one clip per milestone in `clips/`.

**How it works.** The robot's own motors are simulated in MuJoCo with the board moved only by contact. A program (the cross-entropy method, not learning) tries small changes to the motor targets, keeps the best sixth or so, and repeats. By 16:24 it had simulated about 516,000 attempts on the Mac and Adroit.

| Time | Change | Best result | What it taught us |
| --- | --- | --- | --- |
| 15:27 | Free-flight physics only, no robot | A tre flip needs about 9 to 11 J of spin | The board can do it. It must already be turning before the tail leaves the ground |
| 15:29 | Search from Astra's motion, which misses the pop and falls | 78 degrees of spin, 60 of flip | Rewarding feet near the board made it hold on |
| 15:31 | Closeness counts only once the board has turned | 78 of spin, 401 of flip | The flip is easy, the spin is hard |
| 15:34 | Spin counts more | 293 of spin, 390 of flip | No tail pop, and the board landed 95 cm away |
| 15:38 | Pop and landing required | 348 of spin, 387 of flip, popped, front foot caught it | **First full tre flip**, 15:48. The back foot landed 14 cm off the board |
| 15:49 | Rider's weight must travel with the board | Drift down from 0.49 to about 0.28 m/s | The rider was jumping away from the board |
| 15:59 | Random nudges of about 1 degree added to every attempt | 0 of 48 landed | **The earlier results were lucky.** From here only repeatable scoops count |
| 16:10 | Measured two skaters in slow motion | Their path fits free-flight physics to about 3 degrees | They hold the tail down for 60 to 90 degrees of spin. The robot let go about 40 degrees too early |
| 16:13 | Follow the skaters' path, still moving joints | No better after 4 minutes | 435 joint numbers is too clumsy |
| 16:19 | Move the feet instead of the joints, scoop and release only | Spin right in 48 of 48 nudged attempts, flip in 30 to 33 | Far faster. The tail pop is still unreliable, about 10 of 48 |
| 16:33 | Same search, 12 minutes | Follows the skaters' path closely, 2 of 48 nudged attempts pass every scoop check | The tail only grazes the ground, because the back foot stops pressing too soon |
| 16:36 | Landing searched separately from that scoop | Both feet on, 1.2 s, never touched the ground | It was **kneeling on the board**. The rule only asked for both feet touching |
| 16:50 | Only flat soles over the bolts may touch the board | A standing landing within 37 seconds | A precise rule was also easier to search |
| 16:55 | 1.7 s of riding away | "Stopped rolling" from the official scorer | The board jerked back for an instant as the back foot landed |
| 16:58 | Board must keep rolling | **Official tre flip.** 368 degrees of spin, 374 of flip, 364 ms in the air, 24 cm of clearance | 35 of 48 still count with nudges after the scoop, and 0 of 48 with nudges to everything |

The landed motion is `runs/m5/search/feet_best3.npz` plus `land_8.npz`, and `judge.py` scores it. The review video is `runs/m5/search/tre-flip-review.mp4`. **Known weak points:** the tail touches the ground for under 1 ms, motors reach full torque at times, a wrist sinks up to 11 mm into the hip, and the scoop itself still fails when nudged.

Spin and flip count as right within 45 degrees of 360 until 16:19, and within 60 degrees after.

**The skaters' path.** Read by eye from the owner's slow-motion clips, one skater from the toe side and one from the heel side, so expect errors of several degrees. Data, chart and script are in `runs/m5/views/`. The clips belong to other people. Check rights before publishing them.

**World-model test.** Six ways of training it, about 5 minutes each on Adroit, tested on scoops none had seen. Errors are 0.16 s ahead, around the pop. The last column is the correlation between the real and predicted effect of a changed leg movement on the board's spin angle, where 1 is perfect. Full numbers are in `runs/m5/search/adroit/wm1.json`.

| Trained on | Updates | Board error | Effect of a leg change |
| --- | --- | --- | --- |
| Last night's ollies, reused | none | 60 mm, 19 degrees | 0.42 |
| Near-identical scoops | 1,521 | 31 mm, 8 degrees | 0.44 |
| Varied scoops | 1,534 | 21 mm, 6 degrees | 0.67 |
| Varied, board counts 5x | 1,534 | 20 mm, 6 degrees | 0.67 |
| Varied and paired | 496 | 23 mm, 6 degrees | 0.68 |
| Varied, 5 ms steps | 368 | 30 mm, 8 degrees | 0.55 |
| Varied and paired, 5 ms steps | 122 | 34 mm, 9 degrees | 0.56 |

The slower methods got fewer updates in the same time, so the last three are not a fair comparison.

## Every saved policy

Scored on 10 fixed starts each (20 for runs 17 and 18), with no disturbances. This is a quick check. The demo policies were also tested on hundreds of other starts.

<!-- Written by src.train.record. Do not edit below. -->

| Run | Iteration | Rule | Landed | Never fell | Tail strikes | Clearance | Shake | Clip |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| straight | 385 | 1 | 10/10 | 10/10 | 10/10 | 19.0 cm | 0.74 | `straight_000385.mp4` |
| straight | 3038 | 1 | 10/10 | 10/10 | 10/10 | 17.8 cm | 0.51 | `straight_003038.mp4` |
| cue | 2282 | 1 | 10/10 | 10/10 | 10/10 | 17.9 cm | 0.62 | `cue_002282.mp4` |
| full_a | 1157 | 1 | 10/10 | 10/10 | 10/10 | 17.8 cm | 0.68 | `full_a_001157.mp4` |
| small_easy | 472 | 1 | 5/10 | 5/10 | 10/10 | 9.3 cm | 0.90 | `small_easy_000472.mp4` |
| mac_long | 1 | 1 | 6/10 | 3/10 | 10/10 | 12.4 cm | 2.96 | `mac_long_000001.mp4` |
| mac_long | 36 | 1 | 0/10 | 0/10 | 10/10 | 10.3 cm | fell | `mac_long_000036.mp4` |
| mac_long | 65 | 1 | 0/10 | 0/10 | 10/10 | 9.4 cm | fell | `mac_long_000065.mp4` |
| mac_long | 95 | 1 | 0/10 | 0/10 | 10/10 | 7.8 cm | fell | `mac_long_000095.mp4` |
| mac_long | 125 | 1 | 2/10 | 0/10 | 10/10 | 11.4 cm | fell | `mac_long_000125.mp4` |
| mac_long | 156 | 1 | 1/10 | 0/10 | 10/10 | 13.6 cm | fell | `mac_long_000156.mp4` |
| mac_long | 185 | 1 | 6/10 | 3/10 | 10/10 | 12.8 cm | 0.16 | `mac_long_000185.mp4` |
| ollie3 | 88 | 1 | 8/10 | 5/10 | 10/10 | 11.4 cm | 0.28 | `ollie3_000088.mp4` |
| ollie3 | 160 | 1 | 7/10 | 5/10 | 10/10 | 8.6 cm | 1.41 | `ollie3_000160.mp4` |
| ollie3 | 193 | 1 | 7/10 | 3/10 | 10/10 | 11.1 cm | 0.75 | `ollie3_000193.mp4` |
| ollie2 | 85 | 1 | 0/10 | 0/10 | 8/10 | 11.3 cm | fell | `ollie2_000085.mp4` |
| ollie2 | 118 | 1 | 1/10 | 0/10 | 10/10 | 9.9 cm | fell | `ollie2_000118.mp4` |
| ollie1 | 97 | 1 | 0/10 | 0/10 | 3/10 | 0.1 cm | fell | `ollie1_000097.mp4` |
| ollie1 | 161 | 1 | 0/10 | 2/10 | 9/10 | 0.4 cm | 0.36 | `ollie1_000161.mp4` |
| ollie1 | 230 | 1 | 0/10 | 0/10 | 7/10 | 1.1 cm | fell | `ollie1_000230.mp4` |
| ollie1 | 298 | 1 | 0/10 | 4/10 | 6/10 | 0.4 cm | 0.55 | `ollie1_000298.mp4` |
| ollie1 | 311 | 1 | 0/10 | 5/10 | 7/10 | 0.3 cm | 1.66 | `ollie1_000311.mp4` |
| big_easy | 201 | 1 | 0/10 | 0/10 | 2/10 | 0.3 cm | fell | `big_easy_000201.mp4` |
| ride2 | 130 | 1 | 0/10 | 10/10 | 0/10 | 0.0 cm | 0.16 | `ride2_000130.mp4` |
| ride2 | 222 | 1 | 0/10 | 10/10 | 0/10 | 0.0 cm | 0.27 | `ride2_000222.mp4` |
| ride2 | 319 | 1 | 0/10 | 5/10 | 0/10 | 0.0 cm | 0.83 | `ride2_000319.mp4` |
| ride2 | 363 | 1 | 0/10 | 4/10 | 0/10 | 0.1 cm | 0.90 | `ride2_000363.mp4` |
| ride_wm | 138 | 1 | 0/10 | 0/10 | 0/10 | 0.0 cm | fell | `ride_wm_000138.mp4` |
| ride_wm | 237 | 1 | 0/10 | 0/10 | 0/10 | 0.1 cm | fell | `ride_wm_000237.mp4` |
| ride_ppo | 86 | 1 | 0/10 | 0/10 | 0/10 | 0.0 cm | fell | `ride_ppo_000086.mp4` |
| ride_ppo | 167 | 1 | 0/10 | 1/10 | 1/10 | 0.0 cm | 0.08 | `ride_ppo_000167.mp4` |
| ride_ppo | 218 | 1 | 0/10 | 0/10 | 0/10 | 0.1 cm | fell | `ride_ppo_000218.mp4` |
| cue | 199 | 1 | 10/10 | 10/10 | 10/10 | 18.3 cm | 0.90 | `cue_000199.mp4` |
| cue | 412 | 1 | 6/10 | 10/10 | 10/10 | 17.2 cm | 0.91 | `cue_000412.mp4` |
| cue | 624 | 1 | 9/10 | 10/10 | 10/10 | 18.5 cm | 0.62 | `cue_000624.mp4` |
| cue | 834 | 1 | 3/10 | 10/10 | 10/10 | 18.4 cm | 0.79 | `cue_000834.mp4` |
| cue | 1047 | 1 | 8/10 | 10/10 | 10/10 | 17.3 cm | 0.80 | `cue_001047.mp4` |
| cue | 1256 | 1 | 9/10 | 10/10 | 10/10 | 17.9 cm | 1.00 | `cue_001256.mp4` |
| cue | 1461 | 1 | 10/10 | 10/10 | 10/10 | 17.3 cm | 0.88 | `cue_001461.mp4` |
| cue | 1666 | 1 | 10/10 | 10/10 | 10/10 | 17.5 cm | 0.80 | `cue_001666.mp4` |
| cue | 1872 | 1 | 10/10 | 10/10 | 10/10 | 18.1 cm | 0.76 | `cue_001872.mp4` |
| calm_05 | 2634 | 1 | 0/10 | 3/10 | 10/10 | 14.8 cm | 2.12 | `calm_05_002634.mp4` |
| cue | 2078 | 1 | 10/10 | 10/10 | 10/10 | 18.0 cm | 0.74 | `cue_002078.mp4` |
| calm_20 | 2634 | 1 | 10/10 | 10/10 | 10/10 | 18.4 cm | 0.29 | `calm_20_002634.mp4` |
| cue | 2540 | 1 | 10/10 | 10/10 | 10/10 | 17.9 cm | 0.54 | `cue_002540.mp4` |
| cue | 2560 | 1 | 10/10 | 10/10 | 10/10 | 17.9 cm | 0.54 | `cue_002560.mp4` |
| full_a | 259 | 1 | 0/10 | 1/10 | 10/10 | 18.0 cm | 0.08 | `full_a_000259.mp4` |
| full_a | 480 | 1 | 8/10 | 7/10 | 10/10 | 20.9 cm | 1.20 | `full_a_000480.mp4` |
| full_a | 712 | 1 | 10/10 | 10/10 | 10/10 | 17.9 cm | 0.01 | `full_a_000712.mp4` |
| full_a | 946 | 1 | 10/10 | 10/10 | 10/10 | 18.5 cm | 0.67 | `full_a_000946.mp4` |
| full_a | 1315 | 1 | 10/10 | 10/10 | 10/10 | 18.0 cm | 0.68 | `full_a_001315.mp4` |
| small_easy | 195 | 1 | 2/10 | 2/10 | 10/10 | 14.3 cm | 1.00 | `small_easy_000195.mp4` |
| small_easy | 241 | 1 | 4/10 | 5/10 | 10/10 | 13.2 cm | 0.97 | `small_easy_000241.mp4` |
| small_easy | 689 | 1 | 8/10 | 10/10 | 10/10 | 11.8 cm | 0.70 | `small_easy_000689.mp4` |
| small_easy | 769 | 1 | 10/10 | 10/10 | 10/10 | 11.8 cm | 0.50 | `small_easy_000769.mp4` |
| calm_20 | 2870 | 1 | 10/10 | 10/10 | 10/10 | 18.9 cm | 0.00 | `calm_20_002870.mp4` |
| straight | 174 | 1 | 10/10 | 10/10 | 10/10 | 20.2 cm | 0.44 | `straight_000174.mp4` |
| straight | 608 | 1 | 10/10 | 10/10 | 10/10 | 18.8 cm | 0.91 | `straight_000608.mp4` |
| straight | 843 | 1 | 10/10 | 10/10 | 10/10 | 17.7 cm | 0.95 | `straight_000843.mp4` |
| straight | 1056 | 1 | 10/10 | 10/10 | 10/10 | 18.0 cm | 0.77 | `straight_001056.mp4` |
| straight | 1270 | 1 | 7/10 | 10/10 | 10/10 | 18.2 cm | 0.77 | `straight_001270.mp4` |
| straight | 1479 | 1 | 7/10 | 10/10 | 10/10 | 18.3 cm | 0.78 | `straight_001479.mp4` |
| straight | 1687 | 1 | 8/10 | 10/10 | 10/10 | 18.0 cm | 0.68 | `straight_001687.mp4` |
| straight | 1893 | 1 | 9/10 | 10/10 | 10/10 | 18.0 cm | 0.60 | `straight_001893.mp4` |
| straight | 2098 | 1 | 9/10 | 10/10 | 10/10 | 17.9 cm | 0.60 | `straight_002098.mp4` |
| calm_05b | 2632 | 1 | 10/10 | 10/10 | 10/10 | 18.0 cm | 0.42 | `calm_05b_002632.mp4` |
| straight | 2298 | 1 | 9/10 | 10/10 | 10/10 | 18.3 cm | 0.55 | `straight_002298.mp4` |
| straight | 2497 | 1 | 5/10 | 10/10 | 10/10 | 17.8 cm | 0.52 | `straight_002497.mp4` |
| straight | 2695 | 1 | 5/10 | 10/10 | 10/10 | 17.8 cm | 0.51 | `straight_002695.mp4` |
| straight | 2893 | 1 | 10/10 | 10/10 | 10/10 | 17.7 cm | 0.51 | `straight_002893.mp4` |
| big_easy | 437 | 1 | 0/10 | 0/10 | 1/10 | 0.2 cm | fell | `big_easy_000437.mp4` |
| calm_20 | 3107 | 1 | 10/10 | 10/10 | 10/10 | 18.4 cm | 0.00 | `calm_20_003107.mp4` |
| big_easy | 569 | 1 | 0/10 | 0/10 | 0/10 | 0.1 cm | fell | `big_easy_000569.mp4` |
| big_easy | 740 | 1 | 0/10 | 0/10 | 0/10 | 0.2 cm | fell | `big_easy_000740.mp4` |
| calm_05b | 2868 | 1 | 10/10 | 10/10 | 10/10 | 17.8 cm | 0.30 | `calm_05b_002868.mp4` |
| calm_20 | 3344 | 1 | 7/10 | 10/10 | 10/10 | 18.3 cm | 0.00 | `calm_20_003344.mp4` |
| calm_05b | 3101 | 1 | 10/10 | 10/10 | 10/10 | 17.6 cm | 0.29 | `calm_05b_003101.mp4` |
| calm_20 | 3581 | 1 | 5/10 | 10/10 | 10/10 | 18.0 cm | 0.00 | `calm_20_003581.mp4` |
| calm_05b | 3333 | 1 | 10/10 | 10/10 | 10/10 | 17.7 cm | 0.29 | `calm_05b_003333.mp4` |
| calm_20 | 3816 | 1 | 3/10 | 10/10 | 10/10 | 18.1 cm | 0.00 | `calm_20_003816.mp4` |
| calm_05b | 3563 | 1 | 10/10 | 10/10 | 10/10 | 17.8 cm | 0.36 | `calm_05b_003563.mp4` |
| calm_20 | 4053 | 1 | 0/10 | 10/10 | 10/10 | 17.8 cm | 0.00 | `calm_20_004053.mp4` |
| calm_05b | 3792 | 1 | 10/10 | 10/10 | 10/10 | 17.7 cm | 0.36 | `calm_05b_003792.mp4` |
| calm_20 | 4288 | 1 | 0/10 | 10/10 | 10/10 | 18.1 cm | 0.01 | `calm_20_004288.mp4` |
| calm_05b | 4020 | 1 | 10/10 | 10/10 | 10/10 | 17.8 cm | 0.23 | `calm_05b_004020.mp4` |
| calm_20 | 4524 | 1 | 1/10 | 10/10 | 10/10 | 17.7 cm | 0.01 | `calm_20_004524.mp4` |
| calm_05b | 4247 | 1 | 10/10 | 10/10 | 10/10 | 17.8 cm | 0.00 | `calm_05b_004247.mp4` |
| calm_20 | 4759 | 1 | 1/10 | 10/10 | 10/10 | 17.6 cm | 0.00 | `calm_20_004759.mp4` |
| calm_05b | 4474 | 1 | 10/10 | 10/10 | 10/10 | 17.7 cm | 0.00 | `calm_05b_004474.mp4` |
| calm_20 | 4995 | 1 | 2/10 | 10/10 | 10/10 | 17.6 cm | 0.01 | `calm_20_004995.mp4` |
| calm_05b | 4701 | 1 | 8/10 | 10/10 | 10/10 | 17.9 cm | 0.00 | `calm_05b_004701.mp4` |
| calm_20 | 5232 | 1 | 3/10 | 10/10 | 10/10 | 17.7 cm | 0.00 | `calm_20_005232.mp4` |
| calm_05b | 4928 | 1 | 8/10 | 10/10 | 10/10 | 18.0 cm | 0.00 | `calm_05b_004928.mp4` |
| calm_20 | 5468 | 1 | 3/10 | 10/10 | 10/10 | 17.5 cm | 0.00 | `calm_20_005468.mp4` |
| calm_20 | 5492 | 1 | 4/10 | 10/10 | 10/10 | 17.5 cm | 0.00 | `calm_20_005492.mp4` |
| calm_05b | 5154 | 1 | 7/10 | 10/10 | 10/10 | 18.0 cm | 0.00 | `calm_05b_005154.mp4` |
| calm_05b | 5382 | 1 | 9/10 | 10/10 | 10/10 | 17.9 cm | 0.00 | `calm_05b_005382.mp4` |
| calm_05b | 5404 | 1 | 8/10 | 10/10 | 10/10 | 17.9 cm | 0.00 | `calm_05b_005404.mp4` |
| plant_a | 5493 | 1 | 4/20 | 20/20 | 20/20 | 17.5 cm | 0.00 | `plant_a_005493.mp4` |
| plant_b | 2561 | 1 | 20/20 | 20/20 | 20/20 | 17.9 cm | 0.54 | `plant_b_002561.mp4` |
| plant_a | 5648 | 1 | 9/20 | 20/20 | 20/20 | 18.5 cm | 0.01 | `plant_a_005648.mp4` |
| plant_b | 2718 | 1 | 20/20 | 20/20 | 20/20 | 19.1 cm | 0.00 | `plant_b_002718.mp4` |
| plant_a | 5800 | 1 | 5/20 | 20/20 | 20/20 | 18.1 cm | 0.01 | `plant_a_005800.mp4` |
| plant_b | 2874 | 1 | 20/20 | 20/20 | 20/20 | 18.6 cm | 0.00 | `plant_b_002874.mp4` |
| plant_a | 5953 | 1 | 4/20 | 20/20 | 20/20 | 18.0 cm | 0.00 | `plant_a_005953.mp4` |
| plant_b | 3031 | 1 | 20/20 | 20/20 | 20/20 | 18.1 cm | 0.00 | `plant_b_003031.mp4` |
| plant_a | 6105 | 1 | 5/20 | 20/20 | 20/20 | 17.9 cm | 0.01 | `plant_a_006105.mp4` |
| plant_b | 3186 | 1 | 18/20 | 20/20 | 20/20 | 17.8 cm | 0.00 | `plant_b_003186.mp4` |
| plant_b | 3341 | 1 | 20/20 | 20/20 | 20/20 | 17.7 cm | 0.00 | `plant_b_003341.mp4` |
| plant_a | 6257 | 1 | 4/20 | 20/20 | 20/20 | 17.7 cm | 0.01 | `plant_a_006257.mp4` |
| plant_a | 6410 | 1 | 8/20 | 20/20 | 20/20 | 17.9 cm | 0.01 | `plant_a_006410.mp4` |
| plant_b | 3495 | 1 | 18/20 | 20/20 | 20/20 | 17.6 cm | 0.00 | `plant_b_003495.mp4` |
| plant_a | 6563 | 1 | 5/20 | 20/20 | 20/20 | 17.6 cm | 0.01 | `plant_a_006563.mp4` |
| plant_b | 3649 | 1 | 16/20 | 20/20 | 20/20 | 18.2 cm | 0.00 | `plant_b_003649.mp4` |
| plant_a | 6717 | 1 | 3/20 | 20/20 | 20/20 | 17.7 cm | 0.01 | `plant_a_006717.mp4` |
| plant_b | 3804 | 1 | 10/20 | 20/20 | 20/20 | 17.7 cm | 0.00 | `plant_b_003804.mp4` |
| plant_a | 6870 | 1 | 7/20 | 20/20 | 20/20 | 17.7 cm | 0.00 | `plant_a_006870.mp4` |
| plant_b | 3960 | 1 | 11/20 | 20/20 | 20/20 | 17.6 cm | 0.00 | `plant_b_003960.mp4` |
| plant_a | 7022 | 1 | 9/20 | 20/20 | 20/20 | 17.9 cm | 0.00 | `plant_a_007022.mp4` |
| plant_b | 4115 | 1 | 12/20 | 20/20 | 20/20 | 17.5 cm | 0.00 | `plant_b_004115.mp4` |
| plant_a | 7174 | 1 | 3/20 | 20/20 | 20/20 | 17.5 cm | 0.00 | `plant_a_007174.mp4` |
| plant_b | 4269 | 1 | 12/20 | 20/20 | 20/20 | 17.4 cm | 0.01 | `plant_b_004269.mp4` |
| plant_a | 7327 | 1 | 1/20 | 20/20 | 20/20 | 17.6 cm | 0.01 | `plant_a_007327.mp4` |
| plant_b | 4424 | 1 | 14/20 | 20/20 | 20/20 | 17.4 cm | 0.00 | `plant_b_004424.mp4` |
| plant_b | 4580 | 1 | 15/20 | 20/20 | 20/20 | 17.5 cm | 0.01 | `plant_b_004580.mp4` |
| plant_a | 7479 | 1 | 4/20 | 20/20 | 20/20 | 17.6 cm | 0.01 | `plant_a_007479.mp4` |
| plant_a | 7567 | 1 | 5/20 | 20/20 | 20/20 | 17.7 cm | 0.01 | `plant_a_007567.mp4` |
| plant_b | 4674 | 1 | 9/20 | 20/20 | 20/20 | 17.5 cm | 0.01 | `plant_b_004674.mp4` |
| tre_scratch | 586 | 1 | 0/10 | 0/10 | 4/10 | 0.1 cm | fell | `tre_scratch_000586.mp4` |
| tre_from_ollie | 581 | 1 | 0/10 | 0/10 | 2/10 | 0.4 cm | fell | `tre_from_ollie_000581.mp4` |
| tre_scratch | 983 | 1 | 0/10 | 0/10 | 8/10 | 14.0 cm | fell | `tre_scratch_000983.mp4` |
| tre_from_ollie | 986 | 1 | 0/10 | 0/10 | 10/10 | 22.0 cm | fell | `tre_from_ollie_000986.mp4` |
| tre_scratch | 1392 | 1 | 0/10 | 0/10 | 10/10 | 21.7 cm | fell | `tre_scratch_001392.mp4` |
| tre_scratch | 1416 | 1 | 0/10 | 0/10 | 10/10 | 21.6 cm | fell | `tre_scratch_001416.mp4` |
| tre_from_ollie | 1403 | 1 | 0/10 | 0/10 | 10/10 | 25.8 cm | fell | `tre_from_ollie_001403.mp4` |
| tre_scratch | 1660 | 1 | 0/10 | 0/10 | 10/10 | 27.0 cm | fell | `tre_scratch_001660.mp4` |
| tre_from_ollie | 1644 | 1 | 0/10 | 0/10 | 10/10 | 24.1 cm | fell | `tre_from_ollie_001644.mp4` |
| tre_from_ollie | 2054 | 1 | 0/20 | 0/20 | 19/20 | 24.8 cm | fell | `tre_from_ollie_002054.mp4` |
| tre_from_ollie | 2463 | 1 | 1/20 | 0/20 | 20/20 | 24.3 cm | fell | `tre_from_ollie_002463.mp4` |
| tre_scratch | 2077 | 1 | 0/20 | 0/20 | 20/20 | 26.8 cm | fell | `tre_scratch_002077.mp4` |
| tre_scratch | 2492 | 1 | 0/20 | 1/20 | 19/20 | 25.6 cm | 0.05 | `tre_scratch_002492.mp4` |
| tre_from_ollie | 2874 | 1 | 1/20 | 1/20 | 20/20 | 25.6 cm | 0.18 | `tre_from_ollie_002874.mp4` |
| tre_scratch | 2907 | 1 | 2/20 | 1/20 | 20/20 | 26.5 cm | 0.06 | `tre_scratch_002907.mp4` |
| tre_from_ollie | 3285 | 1 | 2/20 | 2/20 | 20/20 | 24.0 cm | 0.04 | `tre_from_ollie_003285.mp4` |
| tre_scratch | 3323 | 1 | 5/20 | 6/20 | 20/20 | 25.2 cm | 0.07 | `tre_scratch_003323.mp4` |
| tre_from_ollie | 3696 | 1 | 1/20 | 2/20 | 20/20 | 24.3 cm | 0.48 | `tre_from_ollie_003696.mp4` |
| tre_scratch | 3739 | 1 | 7/20 | 5/20 | 20/20 | 25.8 cm | 0.04 | `tre_scratch_003739.mp4` |
| tre_from_ollie | 4106 | 1 | 9/20 | 9/20 | 20/20 | 24.2 cm | 0.08 | `tre_from_ollie_004106.mp4` |
| tre_scratch | 4154 | 1 | 10/20 | 4/20 | 20/20 | 25.0 cm | 0.03 | `tre_scratch_004154.mp4` |
| tre_scratch | 4570 | 1 | 8/20 | 6/20 | 20/20 | 24.5 cm | 0.03 | `tre_scratch_004570.mp4` |
| tre_from_ollie | 4515 | 1 | 8/20 | 7/20 | 20/20 | 23.4 cm | 0.06 | `tre_from_ollie_004515.mp4` |
| tre_from_ollie | 4925 | 1 | 16/20 | 13/20 | 20/20 | 23.5 cm | 0.04 | `tre_from_ollie_004925.mp4` |
| tre_scratch | 4986 | 1 | 7/20 | 8/20 | 20/20 | 24.5 cm | 0.03 | `tre_scratch_004986.mp4` |
| tre_from_ollie | 5336 | 1 | 12/20 | 9/20 | 20/20 | 23.8 cm | 0.05 | `tre_from_ollie_005336.mp4` |
| tre_scratch | 5402 | 1 | 19/20 | 16/20 | 20/20 | 24.1 cm | 0.03 | `tre_scratch_005402.mp4` |
| tre_from_ollie | 5746 | 1 | 15/20 | 14/20 | 20/20 | 22.4 cm | 0.05 | `tre_from_ollie_005746.mp4` |
| tre_scratch | 5817 | 1 | 10/20 | 10/20 | 20/20 | 23.7 cm | 0.04 | `tre_scratch_005817.mp4` |
| tre_from_ollie | 6156 | 1 | 11/20 | 14/20 | 20/20 | 24.0 cm | 0.07 | `tre_from_ollie_006156.mp4` |
| tre_scratch | 6231 | 1 | 15/20 | 16/20 | 20/20 | 24.3 cm | 0.03 | `tre_scratch_006231.mp4` |
| tre_from_ollie | 6564 | 1 | 11/20 | 16/20 | 20/20 | 24.1 cm | 0.05 | `tre_from_ollie_006564.mp4` |
| tre_scratch | 6642 | 1 | 13/20 | 11/20 | 20/20 | 25.2 cm | 0.04 | `tre_scratch_006642.mp4` |
| both ollie | 443 | 2 | 0/20 | 0/20 | 20/20 | 2.3 cm | fell | `both-ollie_000443.mp4` |
| both tre flip | 443 | 2 | 8/20 | 11/20 | 20/20 | 24.8 cm | 0.06 | `both-tre-flip_000443.mp4` |
| tre_from_ollie | 6974 | 1 | 19/20 | 18/20 | 20/20 | 23.1 cm | 0.03 | `tre_from_ollie_006974.mp4` |
| tre_scratch | 7053 | 1 | 14/20 | 12/20 | 20/20 | 25.5 cm | 0.04 | `tre_scratch_007053.mp4` |
| tre_scratch | 7461 | 1 | 15/20 | 16/20 | 20/20 | 24.8 cm | 0.04 | `tre_scratch_007461.mp4` |
| both ollie | 1020 | 2 | 0/20 | 0/20 | 20/20 | 0.6 cm | fell | `both-ollie_001020.mp4` |
| tre_from_ollie | 7381 | 1 | 17/20 | 19/20 | 20/20 | 24.1 cm | 0.03 | `tre_from_ollie_007381.mp4` |
| both tre flip | 1020 | 2 | 9/20 | 10/20 | 20/20 | 24.6 cm | 0.04 | `both-tre-flip_001020.mp4` |
| both ollie | 1603 | 2 | 3/20 | 3/20 | 20/20 | 13.2 cm | 0.06 | `both-ollie_001603.mp4` |
| tre_from_ollie | 7790 | 1 | 12/20 | 20/20 | 20/20 | 24.3 cm | 0.03 | `tre_from_ollie_007790.mp4` |
| both tre flip | 1603 | 2 | 11/20 | 12/20 | 20/20 | 24.6 cm | 0.05 | `both-tre-flip_001603.mp4` |
| tre_scratch | 7871 | 1 | 16/20 | 16/20 | 20/20 | 25.1 cm | 0.07 | `tre_scratch_007871.mp4` |
| both ollie | 2186 | 2 | 14/20 | 14/20 | 20/20 | 14.0 cm | 0.02 | `both-ollie_002186.mp4` |
| tre_from_ollie | 8199 | 1 | 16/20 | 15/20 | 20/20 | 23.8 cm | 0.03 | `tre_from_ollie_008199.mp4` |
| both tre flip | 2186 | 2 | 9/20 | 12/20 | 20/20 | 25.4 cm | 0.04 | `both-tre-flip_002186.mp4` |
| tre_scratch | 8283 | 1 | 15/20 | 12/20 | 20/20 | 25.4 cm | 0.04 | `tre_scratch_008283.mp4` |
| both ollie | 2778 | 2 | 16/20 | 15/20 | 20/20 | 13.7 cm | 0.02 | `both-ollie_002778.mp4` |
| both tre flip | 2778 | 2 | 4/20 | 5/20 | 20/20 | 25.1 cm | 0.04 | `both-tre-flip_002778.mp4` |
| tre_from_ollie | 8607 | 1 | 12/20 | 18/20 | 20/20 | 23.0 cm | 0.03 | `tre_from_ollie_008607.mp4` |
| tre_scratch | 8695 | 1 | 18/20 | 17/20 | 20/20 | 25.3 cm | 0.04 | `tre_scratch_008695.mp4` |
| tre_from_ollie | 8962 | 1 | 12/20 | 18/20 | 20/20 | 23.7 cm | 0.02 | `tre_from_ollie_008962.mp4` |
| tre_scratch | 9054 | 1 | 10/20 | 9/20 | 20/20 | 25.4 cm | 0.05 | `tre_scratch_009054.mp4` |
| both ollie | 3370 | 2 | 19/20 | 19/20 | 20/20 | 15.0 cm | 0.01 | `both-ollie_003370.mp4` |
| both tre flip | 3370 | 2 | 5/20 | 6/20 | 20/20 | 25.3 cm | 0.05 | `both-tre-flip_003370.mp4` |
| both ollie | 3967 | 2 | 19/20 | 19/20 | 20/20 | 16.0 cm | 0.01 | `both-ollie_003967.mp4` |
| both tre flip | 3967 | 2 | 4/20 | 4/20 | 20/20 | 26.5 cm | 0.04 | `both-tre-flip_003967.mp4` |
| both ollie | 4565 | 2 | 17/20 | 17/20 | 20/20 | 16.1 cm | 0.01 | `both-ollie_004565.mp4` |
| both tre flip | 4565 | 2 | 13/20 | 15/20 | 20/20 | 25.4 cm | 0.03 | `both-tre-flip_004565.mp4` |
| both ollie | 5163 | 2 | 20/20 | 20/20 | 20/20 | 15.9 cm | 0.01 | `both-ollie_005163.mp4` |
| both tre flip | 5163 | 2 | 15/20 | 15/20 | 20/20 | 25.5 cm | 0.04 | `both-tre-flip_005163.mp4` |
| both ollie | 5763 | 2 | 20/20 | 20/20 | 20/20 | 16.5 cm | 0.01 | `both-ollie_005763.mp4` |
| both tre flip | 5763 | 2 | 13/20 | 13/20 | 20/20 | 25.2 cm | 0.06 | `both-tre-flip_005763.mp4` |
| both ollie | 6364 | 2 | 20/20 | 20/20 | 20/20 | 17.2 cm | 0.01 | `both-ollie_006364.mp4` |
| both tre flip | 6364 | 2 | 14/20 | 14/20 | 20/20 | 24.6 cm | 0.15 | `both-tre-flip_006364.mp4` |
| both ollie | 6964 | 2 | 20/20 | 20/20 | 20/20 | 16.7 cm | 0.01 | `both-ollie_006964.mp4` |
| both tre flip | 6964 | 2 | 13/20 | 13/20 | 20/20 | 25.0 cm | 0.03 | `both-tre-flip_006964.mp4` |
| both ollie | 7563 | 2 | 20/20 | 20/20 | 20/20 | 17.2 cm | 0.01 | `both-ollie_007563.mp4` |
| both tre flip | 7563 | 2 | 14/20 | 16/20 | 20/20 | 25.8 cm | 0.04 | `both-tre-flip_007563.mp4` |
| both ollie | 8163 | 2 | 20/20 | 20/20 | 20/20 | 16.9 cm | 0.01 | `both-ollie_008163.mp4` |
| both tre flip | 8163 | 2 | 9/20 | 9/20 | 20/20 | 25.5 cm | 0.03 | `both-tre-flip_008163.mp4` |
| both ollie | 8763 | 2 | 20/20 | 20/20 | 20/20 | 16.9 cm | 0.01 | `both-ollie_008763.mp4` |
| both tre flip | 8763 | 2 | 13/20 | 13/20 | 20/20 | 25.6 cm | 0.04 | `both-tre-flip_008763.mp4` |
| both ollie | 9361 | 2 | 20/20 | 20/20 | 20/20 | 16.5 cm | 0.01 | `both-ollie_009361.mp4` |
| both tre flip | 9361 | 2 | 7/20 | 7/20 | 20/20 | 25.5 cm | 0.06 | `both-tre-flip_009361.mp4` |
| both ollie | 9960 | 2 | 20/20 | 20/20 | 20/20 | 16.5 cm | 0.01 | `both-ollie_009960.mp4` |
| both tre flip | 9960 | 2 | 13/20 | 14/20 | 20/20 | 25.2 cm | 0.03 | `both-tre-flip_009960.mp4` |
| steady ollie | 9608 | 2 | 20/20 | 20/20 | 20/20 | 16.5 cm | 0.01 | `steady-ollie_009608.mp4` |
| steady tre flip | 9608 | 2 | 5/20 | 5/20 | 20/20 | 24.9 cm | 0.07 | `steady-tre-flip_009608.mp4` |
| both ollie | 10558 | 2 | 20/20 | 20/20 | 20/20 | 17.0 cm | 0.01 | `both-ollie_010558.mp4` |
| both tre flip | 10558 | 2 | 14/20 | 14/20 | 20/20 | 25.8 cm | 0.03 | `both-tre-flip_010558.mp4` |
| steady ollie | 10025 | 2 | 20/20 | 20/20 | 20/20 | 16.6 cm | 0.02 | `steady-ollie_010025.mp4` |
| steady tre flip | 10025 | 2 | 9/20 | 9/20 | 20/20 | 25.1 cm | 0.05 | `steady-tre-flip_010025.mp4` |
| both ollie | 11158 | 2 | 20/20 | 20/20 | 20/20 | 17.0 cm | 0.01 | `both-ollie_011158.mp4` |
| both tre flip | 11158 | 2 | 14/20 | 14/20 | 20/20 | 25.3 cm | 0.03 | `both-tre-flip_011158.mp4` |
| steady ollie | 10440 | 2 | 20/20 | 20/20 | 20/20 | 16.6 cm | 0.02 | `steady-ollie_010440.mp4` |
| steady tre flip | 10440 | 2 | 12/20 | 12/20 | 20/20 | 24.9 cm | 0.04 | `steady-tre-flip_010440.mp4` |
| both ollie | 11758 | 2 | 20/20 | 20/20 | 20/20 | 17.2 cm | 0.01 | `both-ollie_011758.mp4` |
| both tre flip | 11758 | 2 | 14/20 | 14/20 | 20/20 | 25.9 cm | 0.03 | `both-tre-flip_011758.mp4` |
| steady ollie | 10855 | 2 | 20/20 | 20/20 | 20/20 | 16.6 cm | 0.02 | `steady-ollie_010855.mp4` |
| steady tre flip | 10855 | 2 | 17/20 | 17/20 | 20/20 | 25.0 cm | 0.03 | `steady-tre-flip_010855.mp4` |
| both ollie | 12357 | 2 | 20/20 | 20/20 | 20/20 | 16.8 cm | 0.01 | `both-ollie_012357.mp4` |
| both tre flip | 12357 | 2 | 17/20 | 18/20 | 20/20 | 25.4 cm | 0.04 | `both-tre-flip_012357.mp4` |
| steady ollie | 11271 | 2 | 20/20 | 20/20 | 20/20 | 16.6 cm | 0.02 | `steady-ollie_011271.mp4` |
| steady tre flip | 11271 | 2 | 16/20 | 17/20 | 20/20 | 25.2 cm | 0.03 | `steady-tre-flip_011271.mp4` |
| both ollie | 12951 | 2 | 20/20 | 20/20 | 20/20 | 16.8 cm | 0.01 | `both-ollie_012951.mp4` |
| both tre flip | 12951 | 2 | 14/20 | 15/20 | 20/20 | 25.7 cm | 0.03 | `both-tre-flip_012951.mp4` |
| steady ollie | 11687 | 2 | 20/20 | 20/20 | 20/20 | 16.7 cm | 0.02 | `steady-ollie_011687.mp4` |
| steady tre flip | 11687 | 2 | 17/20 | 18/20 | 20/20 | 25.3 cm | 0.03 | `steady-tre-flip_011687.mp4` |
| both ollie | 13446 | 2 | 20/20 | 20/20 | 20/20 | 17.0 cm | 0.01 | `both-ollie_013446.mp4` |
| both tre flip | 13446 | 2 | 17/20 | 17/20 | 20/20 | 25.4 cm | 0.03 | `both-tre-flip_013446.mp4` |
| steady ollie | 12103 | 2 | 20/20 | 20/20 | 20/20 | 16.7 cm | 0.02 | `steady-ollie_012103.mp4` |
| steady tre flip | 12103 | 2 | 16/20 | 17/20 | 20/20 | 25.4 cm | 0.03 | `steady-tre-flip_012103.mp4` |
| steady ollie | 12520 | 2 | 20/20 | 20/20 | 20/20 | 16.9 cm | 0.02 | `steady-ollie_012520.mp4` |
| steady tre flip | 12520 | 2 | 18/20 | 19/20 | 20/20 | 25.3 cm | 0.02 | `steady-tre-flip_012520.mp4` |
| steady ollie | 12936 | 2 | 20/20 | 20/20 | 20/20 | 16.8 cm | 0.02 | `steady-ollie_012936.mp4` |
| steady tre flip | 12936 | 2 | 17/20 | 18/20 | 20/20 | 25.2 cm | 0.03 | `steady-tre-flip_012936.mp4` |
| steady ollie | 13349 | 2 | 20/20 | 20/20 | 20/20 | 16.8 cm | 0.02 | `steady-ollie_013349.mp4` |
| steady tre flip | 13349 | 2 | 17/20 | 20/20 | 20/20 | 25.3 cm | 0.03 | `steady-tre-flip_013349.mp4` |
| steady ollie | 13763 | 2 | 20/20 | 20/20 | 20/20 | 16.7 cm | 0.02 | `steady-ollie_013763.mp4` |
| steady tre flip | 13763 | 2 | 16/20 | 20/20 | 20/20 | 25.1 cm | 0.03 | `steady-tre-flip_013763.mp4` |
| steady ollie | 14176 | 2 | 20/20 | 20/20 | 20/20 | 16.7 cm | 0.02 | `steady-ollie_014176.mp4` |
| steady tre flip | 14176 | 2 | 17/20 | 20/20 | 20/20 | 25.2 cm | 0.02 | `steady-tre-flip_014176.mp4` |
| steady ollie | 14591 | 2 | 20/20 | 20/20 | 20/20 | 16.7 cm | 0.01 | `steady-ollie_014591.mp4` |
| steady tre flip | 14591 | 2 | 15/20 | 20/20 | 20/20 | 25.0 cm | 0.03 | `steady-tre-flip_014591.mp4` |
| steady ollie | 15005 | 2 | 20/20 | 20/20 | 20/20 | 16.7 cm | 0.01 | `steady-ollie_015005.mp4` |
| steady tre flip | 15005 | 2 | 17/20 | 20/20 | 20/20 | 25.1 cm | 0.03 | `steady-tre-flip_015005.mp4` |
| steady ollie | 15418 | 2 | 20/20 | 20/20 | 20/20 | 16.9 cm | 0.01 | `steady-ollie_015418.mp4` |
| steady tre flip | 15418 | 2 | 18/20 | 18/20 | 20/20 | 25.5 cm | 0.03 | `steady-tre-flip_015418.mp4` |
| steady ollie | 15831 | 2 | 20/20 | 20/20 | 20/20 | 17.1 cm | 0.01 | `steady-ollie_015831.mp4` |
| steady tre flip | 15831 | 2 | 15/20 | 15/20 | 20/20 | 25.3 cm | 0.02 | `steady-tre-flip_015831.mp4` |
| steady ollie | 16245 | 2 | 20/20 | 20/20 | 20/20 | 17.1 cm | 0.01 | `steady-ollie_016245.mp4` |
| steady tre flip | 16245 | 2 | 12/20 | 12/20 | 20/20 | 25.6 cm | 0.03 | `steady-tre-flip_016245.mp4` |
| steady ollie | 16659 | 2 | 20/20 | 20/20 | 20/20 | 17.2 cm | 0.01 | `steady-ollie_016659.mp4` |
| steady tre flip | 16659 | 2 | 18/20 | 18/20 | 20/20 | 25.5 cm | 0.03 | `steady-tre-flip_016659.mp4` |
| steady ollie | 17074 | 2 | 20/20 | 20/20 | 20/20 | 17.2 cm | 0.02 | `steady-ollie_017074.mp4` |
| steady tre flip | 17074 | 2 | 19/20 | 19/20 | 20/20 | 25.4 cm | 0.03 | `steady-tre-flip_017074.mp4` |
| steady ollie | 17487 | 2 | 20/20 | 20/20 | 20/20 | 17.1 cm | 0.01 | `steady-ollie_017487.mp4` |
| steady tre flip | 17487 | 2 | 17/20 | 17/20 | 20/20 | 25.2 cm | 0.03 | `steady-tre-flip_017487.mp4` |
| steady ollie | 17901 | 2 | 20/20 | 20/20 | 20/20 | 17.1 cm | 0.01 | `steady-ollie_017901.mp4` |
| steady tre flip | 17901 | 2 | 17/20 | 17/20 | 20/20 | 25.1 cm | 0.03 | `steady-tre-flip_017901.mp4` |
| steady ollie | 18311 | 2 | 20/20 | 20/20 | 20/20 | 17.1 cm | 0.01 | `steady-ollie_018311.mp4` |
| steady tre flip | 18311 | 2 | 16/20 | 17/20 | 20/20 | 24.9 cm | 0.03 | `steady-tre-flip_018311.mp4` |
| both_skips ollie | 13688 | 2 | 20/20 | 20/20 | 20/20 | 17.3 cm | 0.01 | `both_skips-ollie_013688.mp4` |
| both_skips tre flip | 13688 | 2 | 15/20 | 15/20 | 20/20 | 25.3 cm | 0.02 | `both_skips-tre-flip_013688.mp4` |
| steady ollie | 18645 | 2 | 20/20 | 20/20 | 20/20 | 17.0 cm | 0.01 | `steady-ollie_018645.mp4` |
| steady tre flip | 18645 | 2 | 20/20 | 20/20 | 20/20 | 24.9 cm | 0.03 | `steady-tre-flip_018645.mp4` |
| both_skips ollie | 14095 | 2 | 20/20 | 20/20 | 20/20 | 16.7 cm | 0.01 | `both_skips-ollie_014095.mp4` |
| both_skips tre flip | 14095 | 2 | 16/20 | 16/20 | 20/20 | 25.7 cm | 0.03 | `both_skips-tre-flip_014095.mp4` |
| steady_skips ollie | 18885 | 2 | 20/20 | 20/20 | 20/20 | 17.2 cm | 0.01 | `steady_skips-ollie_018885.mp4` |
| steady_skips tre flip | 18885 | 2 | 19/20 | 19/20 | 20/20 | 24.7 cm | 0.02 | `steady_skips-tre-flip_018885.mp4` |
| both_skips ollie | 14502 | 2 | 20/20 | 20/20 | 20/20 | 16.8 cm | 0.01 | `both_skips-ollie_014502.mp4` |
| both_skips tre flip | 14502 | 2 | 16/20 | 16/20 | 20/20 | 25.6 cm | 0.03 | `both_skips-tre-flip_014502.mp4` |
| steady_skips ollie | 19290 | 2 | 20/20 | 20/20 | 20/20 | 17.2 cm | 0.01 | `steady_skips-ollie_019290.mp4` |
| steady_skips tre flip | 19290 | 2 | 17/20 | 17/20 | 20/20 | 25.0 cm | 0.02 | `steady_skips-tre-flip_019290.mp4` |
| both_skips ollie | 14910 | 2 | 20/20 | 20/20 | 20/20 | 16.9 cm | 0.02 | `both_skips-ollie_014910.mp4` |
| both_skips tre flip | 14910 | 2 | 13/20 | 13/20 | 20/20 | 25.6 cm | 0.02 | `both_skips-tre-flip_014910.mp4` |
| steady_skips ollie | 19687 | 2 | 20/20 | 20/20 | 20/20 | 17.1 cm | 0.01 | `steady_skips-ollie_019687.mp4` |
| steady_skips tre flip | 19687 | 2 | 16/20 | 16/20 | 20/20 | 25.1 cm | 0.03 | `steady_skips-tre-flip_019687.mp4` |
| both_skips ollie | 15305 | 2 | 20/20 | 20/20 | 20/20 | 16.5 cm | 0.01 | `both_skips-ollie_015305.mp4` |
| both_skips tre flip | 15305 | 2 | 19/20 | 19/20 | 20/20 | 24.8 cm | 0.03 | `both_skips-tre-flip_015305.mp4` |
| steady_skips ollie | 20079 | 2 | 20/20 | 20/20 | 20/20 | 17.0 cm | 0.01 | `steady_skips-ollie_020079.mp4` |
| steady_skips tre flip | 20079 | 2 | 17/20 | 17/20 | 20/20 | 24.9 cm | 0.03 | `steady_skips-tre-flip_020079.mp4` |
| both_skips ollie | 15697 | 2 | 20/20 | 20/20 | 20/20 | 16.5 cm | 0.01 | `both_skips-ollie_015697.mp4` |
| both_skips tre flip | 15697 | 2 | 14/20 | 14/20 | 20/20 | 25.1 cm | 0.03 | `both_skips-tre-flip_015697.mp4` |
| steady_skips ollie | 20470 | 2 | 20/20 | 20/20 | 20/20 | 17.0 cm | 0.01 | `steady_skips-ollie_020470.mp4` |
| steady_skips tre flip | 20470 | 2 | 17/20 | 17/20 | 20/20 | 24.9 cm | 0.03 | `steady_skips-tre-flip_020470.mp4` |
| both_skips ollie | 16090 | 2 | 20/20 | 20/20 | 20/20 | 16.8 cm | 0.01 | `both_skips-ollie_016090.mp4` |
| both_skips tre flip | 16090 | 2 | 18/20 | 18/20 | 20/20 | 25.5 cm | 0.04 | `both_skips-tre-flip_016090.mp4` |
| steady_skips ollie | 20861 | 2 | 20/20 | 20/20 | 20/20 | 16.9 cm | 0.01 | `steady_skips-ollie_020861.mp4` |
| steady_skips tre flip | 20861 | 2 | 18/20 | 19/20 | 20/20 | 24.9 cm | 0.04 | `steady_skips-tre-flip_020861.mp4` |
| both_skips ollie | 16482 | 2 | 20/20 | 20/20 | 20/20 | 16.7 cm | 0.01 | `both_skips-ollie_016482.mp4` |
| both_skips tre flip | 16482 | 2 | 20/20 | 20/20 | 20/20 | 25.6 cm | 0.02 | `both_skips-tre-flip_016482.mp4` |
| steady_skips ollie | 21251 | 2 | 20/20 | 20/20 | 20/20 | 16.9 cm | 0.01 | `steady_skips-ollie_021251.mp4` |
| steady_skips tre flip | 21251 | 2 | 19/20 | 20/20 | 20/20 | 25.0 cm | 0.04 | `steady_skips-tre-flip_021251.mp4` |
| both_skips ollie | 16874 | 2 | 20/20 | 20/20 | 20/20 | 16.9 cm | 0.01 | `both_skips-ollie_016874.mp4` |
| both_skips tre flip | 16874 | 2 | 18/20 | 18/20 | 20/20 | 25.8 cm | 0.02 | `both_skips-tre-flip_016874.mp4` |
| steady_skips ollie | 21643 | 2 | 20/20 | 20/20 | 20/20 | 17.0 cm | 0.01 | `steady_skips-ollie_021643.mp4` |
| steady_skips tre flip | 21643 | 2 | 19/20 | 19/20 | 20/20 | 25.0 cm | 0.04 | `steady_skips-tre-flip_021643.mp4` |
| both_skips ollie | 17266 | 2 | 20/20 | 20/20 | 20/20 | 16.5 cm | 0.01 | `both_skips-ollie_017266.mp4` |
| both_skips tre flip | 17266 | 2 | 18/20 | 18/20 | 20/20 | 26.0 cm | 0.03 | `both_skips-tre-flip_017266.mp4` |
| steady_skips ollie | 22035 | 2 | 20/20 | 20/20 | 20/20 | 17.0 cm | 0.01 | `steady_skips-ollie_022035.mp4` |
| steady_skips tre flip | 22035 | 2 | 20/20 | 20/20 | 20/20 | 25.1 cm | 0.04 | `steady_skips-tre-flip_022035.mp4` |
| both_skips ollie | 17657 | 2 | 20/20 | 20/20 | 20/20 | 16.6 cm | 0.02 | `both_skips-ollie_017657.mp4` |
| both_skips tre flip | 17657 | 2 | 18/20 | 18/20 | 20/20 | 25.9 cm | 0.04 | `both_skips-tre-flip_017657.mp4` |
| steady_skips ollie | 22427 | 2 | 20/20 | 20/20 | 20/20 | 17.0 cm | 0.01 | `steady_skips-ollie_022427.mp4` |
| steady_skips tre flip | 22427 | 2 | 19/20 | 19/20 | 20/20 | 25.1 cm | 0.04 | `steady_skips-tre-flip_022427.mp4` |
| both_skips ollie | 18048 | 2 | 20/20 | 20/20 | 20/20 | 16.8 cm | 0.02 | `both_skips-ollie_018048.mp4` |
| both_skips tre flip | 18048 | 2 | 20/20 | 20/20 | 20/20 | 25.4 cm | 0.03 | `both_skips-tre-flip_018048.mp4` |
| steady_skips ollie | 22818 | 2 | 20/20 | 20/20 | 20/20 | 17.0 cm | 0.01 | `steady_skips-ollie_022818.mp4` |
| steady_skips tre flip | 22818 | 2 | 19/20 | 19/20 | 20/20 | 25.0 cm | 0.03 | `steady_skips-tre-flip_022818.mp4` |
| both_skips ollie | 18440 | 2 | 20/20 | 20/20 | 20/20 | 16.7 cm | 0.01 | `both_skips-ollie_018440.mp4` |
| both_skips tre flip | 18440 | 2 | 18/20 | 18/20 | 20/20 | 25.6 cm | 0.04 | `both_skips-tre-flip_018440.mp4` |
| steady_skips ollie | 23208 | 2 | 20/20 | 20/20 | 20/20 | 17.0 cm | 0.01 | `steady_skips-ollie_023208.mp4` |
| steady_skips tre flip | 23208 | 2 | 20/20 | 20/20 | 20/20 | 25.1 cm | 0.03 | `steady_skips-tre-flip_023208.mp4` |
| both_skips ollie | 18833 | 2 | 20/20 | 20/20 | 20/20 | 16.6 cm | 0.02 | `both_skips-ollie_018833.mp4` |
| both_skips tre flip | 18833 | 2 | 16/20 | 16/20 | 20/20 | 25.7 cm | 0.04 | `both_skips-tre-flip_018833.mp4` |
| steady_skips ollie | 23598 | 2 | 20/20 | 20/20 | 20/20 | 17.0 cm | 0.01 | `steady_skips-ollie_023598.mp4` |
| steady_skips tre flip | 23598 | 2 | 19/20 | 19/20 | 20/20 | 25.2 cm | 0.03 | `steady_skips-tre-flip_023598.mp4` |
| both_skips ollie | 19225 | 2 | 20/20 | 20/20 | 20/20 | 16.3 cm | 0.01 | `both_skips-ollie_019225.mp4` |
| both_skips tre flip | 19225 | 2 | 15/20 | 16/20 | 20/20 | 25.6 cm | 0.03 | `both_skips-tre-flip_019225.mp4` |
| steady_skips ollie | 23992 | 2 | 20/20 | 20/20 | 20/20 | 17.2 cm | 0.01 | `steady_skips-ollie_023992.mp4` |
| steady_skips tre flip | 23992 | 2 | 20/20 | 20/20 | 20/20 | 25.0 cm | 0.03 | `steady_skips-tre-flip_023992.mp4` |
| both_skips ollie | 19624 | 2 | 20/20 | 20/20 | 20/20 | 16.2 cm | 0.01 | `both_skips-ollie_019624.mp4` |
| both_skips tre flip | 19624 | 2 | 17/20 | 17/20 | 20/20 | 25.7 cm | 0.03 | `both_skips-tre-flip_019624.mp4` |
| stand_up ollie | 19461 | 2 | 20/20 | 20/20 | 20/20 | 16.6 cm | 0.01 | `stand_up-ollie_019461.mp4` |
| stand_up tre flip | 19461 | 2 | 18/20 | 18/20 | 20/20 | 25.6 cm | 0.02 | `stand_up-tre-flip_019461.mp4` |
| steady_skips ollie | 24397 | 2 | 20/20 | 20/20 | 20/20 | 17.5 cm | 0.01 | `steady_skips-ollie_024397.mp4` |
| steady_skips tre flip | 24397 | 2 | 20/20 | 20/20 | 20/20 | 25.0 cm | 0.03 | `steady_skips-tre-flip_024397.mp4` |
| both_skips ollie | 20028 | 2 | 20/20 | 20/20 | 20/20 | 16.4 cm | 0.01 | `both_skips-ollie_020028.mp4` |
| both_skips tre flip | 20028 | 2 | 20/20 | 20/20 | 20/20 | 25.6 cm | 0.04 | `both_skips-tre-flip_020028.mp4` |
| stand_up ollie | 19865 | 2 | 20/20 | 20/20 | 20/20 | 16.2 cm | 0.01 | `stand_up-ollie_019865.mp4` |
| stand_up tre flip | 19865 | 2 | 16/20 | 16/20 | 20/20 | 25.6 cm | 0.02 | `stand_up-tre-flip_019865.mp4` |
| steady_skips ollie | 24803 | 2 | 20/20 | 20/20 | 20/20 | 17.6 cm | 0.01 | `steady_skips-ollie_024803.mp4` |
| steady_skips tre flip | 24803 | 2 | 19/20 | 19/20 | 20/20 | 25.1 cm | 0.03 | `steady_skips-tre-flip_024803.mp4` |
| both_skips ollie | 20431 | 2 | 20/20 | 20/20 | 20/20 | 16.4 cm | 0.01 | `both_skips-ollie_020431.mp4` |
| both_skips tre flip | 20431 | 2 | 19/20 | 19/20 | 20/20 | 26.3 cm | 0.03 | `both_skips-tre-flip_020431.mp4` |
| stand_up ollie | 20269 | 2 | 20/20 | 20/20 | 20/20 | 16.2 cm | 0.01 | `stand_up-ollie_020269.mp4` |
| stand_up tre flip | 20269 | 2 | 17/20 | 17/20 | 20/20 | 25.2 cm | 0.03 | `stand_up-tre-flip_020269.mp4` |
| steady_skips ollie | 25210 | 2 | 20/20 | 20/20 | 20/20 | 17.5 cm | 0.01 | `steady_skips-ollie_025210.mp4` |
| steady_skips tre flip | 25210 | 2 | 20/20 | 20/20 | 20/20 | 25.1 cm | 0.03 | `steady_skips-tre-flip_025210.mp4` |
| both_skips ollie | 20835 | 2 | 20/20 | 20/20 | 20/20 | 16.5 cm | 0.01 | `both_skips-ollie_020835.mp4` |
| both_skips tre flip | 20835 | 2 | 9/20 | 9/20 | 20/20 | 25.7 cm | 0.04 | `both_skips-tre-flip_020835.mp4` |
| stand_up ollie | 20674 | 2 | 20/20 | 20/20 | 20/20 | 16.5 cm | 0.01 | `stand_up-ollie_020674.mp4` |
| stand_up tre flip | 20674 | 2 | 13/20 | 13/20 | 20/20 | 24.9 cm | 0.03 | `stand_up-tre-flip_020674.mp4` |
| steady_skips ollie | 25618 | 2 | 20/20 | 20/20 | 20/20 | 17.5 cm | 0.01 | `steady_skips-ollie_025618.mp4` |
| steady_skips tre flip | 25618 | 2 | 20/20 | 20/20 | 20/20 | 25.1 cm | 0.04 | `steady_skips-tre-flip_025618.mp4` |
| both_skips ollie | 21239 | 2 | 20/20 | 20/20 | 20/20 | 16.7 cm | 0.01 | `both_skips-ollie_021239.mp4` |
| both_skips tre flip | 21239 | 2 | 16/20 | 17/20 | 20/20 | 25.0 cm | 0.03 | `both_skips-tre-flip_021239.mp4` |
| stand_up ollie | 21071 | 2 | 20/20 | 20/20 | 20/20 | 16.4 cm | 0.02 | `stand_up-ollie_021071.mp4` |
| stand_up tre flip | 21071 | 2 | 17/20 | 17/20 | 20/20 | 25.7 cm | 0.02 | `stand_up-tre-flip_021071.mp4` |
| steady_skips ollie | 26026 | 2 | 20/20 | 20/20 | 20/20 | 17.4 cm | 0.01 | `steady_skips-ollie_026026.mp4` |
| steady_skips tre flip | 26026 | 2 | 19/20 | 20/20 | 20/20 | 25.1 cm | 0.04 | `steady_skips-tre-flip_026026.mp4` |
| both_skips ollie | 21644 | 2 | 20/20 | 20/20 | 20/20 | 16.4 cm | 0.01 | `both_skips-ollie_021644.mp4` |
| both_skips tre flip | 21644 | 2 | 12/20 | 12/20 | 20/20 | 25.5 cm | 0.03 | `both_skips-tre-flip_021644.mp4` |
| stand_up ollie | 21469 | 2 | 20/20 | 20/20 | 20/20 | 16.9 cm | 0.01 | `stand_up-ollie_021469.mp4` |
| both_skips ollie | 22047 | 2 | 20/20 | 20/20 | 20/20 | 16.4 cm | 0.01 | `both_skips-ollie_022047.mp4` |
| stand_up tre flip | 21469 | 2 | 12/20 | 12/20 | 20/20 | 25.8 cm | 0.04 | `stand_up-tre-flip_021469.mp4` |
| steady_skips ollie | 26432 | 2 | 20/20 | 20/20 | 20/20 | 17.4 cm | 0.01 | `steady_skips-ollie_026432.mp4` |
| steady_skips tre flip | 26432 | 2 | 20/20 | 20/20 | 20/20 | 25.1 cm | 0.04 | `steady_skips-tre-flip_026432.mp4` |
| both_skips tre flip | 22047 | 2 | 14/20 | 14/20 | 20/20 | 25.4 cm | 0.03 | `both_skips-tre-flip_022047.mp4` |
| both_skips ollie | 22375 | 2 | 20/20 | 20/20 | 20/20 | 16.5 cm | 0.01 | `both_skips-ollie_022375.mp4` |
| stand_up ollie | 21870 | 2 | 20/20 | 20/20 | 20/20 | 17.0 cm | 0.01 | `stand_up-ollie_021870.mp4` |
| stand_up tre flip | 21870 | 2 | 12/20 | 12/20 | 20/20 | 25.7 cm | 0.02 | `stand_up-tre-flip_021870.mp4` |
| steady_skips ollie | 26840 | 2 | 20/20 | 20/20 | 20/20 | 17.3 cm | 0.01 | `steady_skips-ollie_026840.mp4` |
| both_skips tre flip | 22375 | 2 | 17/20 | 17/20 | 20/20 | 25.5 cm | 0.03 | `both_skips-tre-flip_022375.mp4` |
| steady_skips tre flip | 26840 | 2 | 19/20 | 19/20 | 20/20 | 25.0 cm | 0.04 | `steady_skips-tre-flip_026840.mp4` |
| stand_up ollie | 22271 | 2 | 20/20 | 20/20 | 20/20 | 16.9 cm | 0.01 | `stand_up-ollie_022271.mp4` |
| stand_up tre flip | 22271 | 2 | 13/20 | 13/20 | 20/20 | 25.2 cm | 0.02 | `stand_up-tre-flip_022271.mp4` |
| steady_skips ollie | 27243 | 2 | 20/20 | 20/20 | 20/20 | 17.3 cm | 0.01 | `steady_skips-ollie_027243.mp4` |
| stand_steady ollie | 27084 | 2 | 20/20 | 20/20 | 20/20 | 17.2 cm | 0.01 | `stand_steady-ollie_027084.mp4` |
| steady_skips tre flip | 27243 | 2 | 19/20 | 19/20 | 20/20 | 25.2 cm | 0.03 | `steady_skips-tre-flip_027243.mp4` |
| stand_steady tre flip | 27084 | 2 | 19/20 | 17/20 | 20/20 | 25.2 cm | 0.54 | `stand_steady-tre-flip_027084.mp4` |
| stand_up ollie | 22672 | 2 | 20/20 | 20/20 | 20/20 | 16.8 cm | 0.02 | `stand_up-ollie_022672.mp4` |
| steady_skips ollie | 27569 | 2 | 20/20 | 20/20 | 20/20 | 17.3 cm | 0.01 | `steady_skips-ollie_027569.mp4` |
| stand_steady ollie | 27500 | 2 | 20/20 | 20/20 | 20/20 | 17.1 cm | 0.01 | `stand_steady-ollie_027500.mp4` |
| stand_up tre flip | 22672 | 2 | 15/20 | 15/20 | 20/20 | 25.9 cm | 0.02 | `stand_up-tre-flip_022672.mp4` |
| steady_skips tre flip | 27569 | 2 | 20/20 | 20/20 | 20/20 | 25.5 cm | 0.03 | `steady_skips-tre-flip_027569.mp4` |
| stand_steady tre flip | 27500 | 2 | 19/20 | 20/20 | 20/20 | 25.3 cm | 0.06 | `stand_steady-tre-flip_027500.mp4` |
| stand_up ollie | 23070 | 2 | 20/20 | 20/20 | 20/20 | 16.5 cm | 0.01 | `stand_up-ollie_023070.mp4` |
| stand_up tre flip | 23070 | 2 | 10/20 | 10/20 | 20/20 | 26.2 cm | 0.03 | `stand_up-tre-flip_023070.mp4` |
| stand_steady ollie | 27920 | 2 | 20/20 | 20/20 | 20/20 | 16.9 cm | 0.01 | `stand_steady-ollie_027920.mp4` |
| stand_steady tre flip | 27920 | 2 | 20/20 | 20/20 | 20/20 | 25.1 cm | 0.03 | `stand_steady-tre-flip_027920.mp4` |
| stand_up ollie | 23475 | 2 | 20/20 | 20/20 | 20/20 | 16.6 cm | 0.03 | `stand_up-ollie_023475.mp4` |
| stand_up tre flip | 23475 | 2 | 12/20 | 12/20 | 20/20 | 25.9 cm | 0.02 | `stand_up-tre-flip_023475.mp4` |
| stand_steady ollie | 28338 | 2 | 20/20 | 20/20 | 20/20 | 16.8 cm | 0.01 | `stand_steady-ollie_028338.mp4` |
| stand_steady tre flip | 28338 | 2 | 20/20 | 20/20 | 20/20 | 25.3 cm | 0.02 | `stand_steady-tre-flip_028338.mp4` |
| stand_up ollie | 23878 | 2 | 20/20 | 20/20 | 20/20 | 16.6 cm | 0.02 | `stand_up-ollie_023878.mp4` |
| stand_steady ollie | 28755 | 2 | 20/20 | 20/20 | 20/20 | 16.8 cm | 0.01 | `stand_steady-ollie_028755.mp4` |
| stand_up tre flip | 23878 | 2 | 14/20 | 14/20 | 20/20 | 25.4 cm | 0.03 | `stand_up-tre-flip_023878.mp4` |
| stand_steady tre flip | 28755 | 2 | 19/20 | 19/20 | 20/20 | 25.2 cm | 0.02 | `stand_steady-tre-flip_028755.mp4` |
| stand_up ollie | 24284 | 2 | 20/20 | 20/20 | 20/20 | 16.6 cm | 0.01 | `stand_up-ollie_024284.mp4` |
| stand_up tre flip | 24284 | 2 | 10/20 | 10/20 | 20/20 | 26.1 cm | 0.08 | `stand_up-tre-flip_024284.mp4` |
| stand_steady ollie | 29173 | 2 | 20/20 | 20/20 | 20/20 | 16.8 cm | 0.01 | `stand_steady-ollie_029173.mp4` |
| stand_steady tre flip | 29173 | 2 | 20/20 | 20/20 | 20/20 | 25.1 cm | 0.02 | `stand_steady-tre-flip_029173.mp4` |
| stand_up ollie | 24690 | 2 | 20/20 | 20/20 | 20/20 | 16.4 cm | 0.02 | `stand_up-ollie_024690.mp4` |
| stand_up tre flip | 24690 | 2 | 12/20 | 12/20 | 20/20 | 25.4 cm | 0.06 | `stand_up-tre-flip_024690.mp4` |
| stand_steady ollie | 29589 | 2 | 20/20 | 20/20 | 20/20 | 16.6 cm | 0.01 | `stand_steady-ollie_029589.mp4` |
| stand_steady tre flip | 29589 | 2 | 20/20 | 20/20 | 20/20 | 25.3 cm | 0.02 | `stand_steady-tre-flip_029589.mp4` |
| stand_up ollie | 25095 | 2 | 20/20 | 20/20 | 20/20 | 16.4 cm | 0.01 | `stand_up-ollie_025095.mp4` |
| stand_steady ollie | 30003 | 2 | 20/20 | 20/20 | 20/20 | 16.7 cm | 0.01 | `stand_steady-ollie_030003.mp4` |
| stand_up tre flip | 25095 | 2 | 16/20 | 17/20 | 20/20 | 25.6 cm | 0.03 | `stand_up-tre-flip_025095.mp4` |
| stand_steady tre flip | 30003 | 2 | 20/20 | 20/20 | 20/20 | 25.3 cm | 0.02 | `stand_steady-tre-flip_030003.mp4` |
| stand_up ollie | 25501 | 2 | 20/20 | 20/20 | 20/20 | 16.8 cm | 0.01 | `stand_up-ollie_025501.mp4` |
| stand_up tre flip | 25501 | 2 | 17/20 | 17/20 | 20/20 | 25.4 cm | 0.04 | `stand_up-tre-flip_025501.mp4` |
| stand_steady ollie | 30421 | 2 | 20/20 | 20/20 | 20/20 | 16.8 cm | 0.01 | `stand_steady-ollie_030421.mp4` |
| stand_steady tre flip | 30421 | 2 | 19/20 | 19/20 | 20/20 | 25.2 cm | 0.03 | `stand_steady-tre-flip_030421.mp4` |
| stand_steady ollie | 30840 | 2 | 20/20 | 20/20 | 20/20 | 16.7 cm | 0.01 | `stand_steady-ollie_030840.mp4` |
| stand_steady tre flip | 30840 | 2 | 20/20 | 20/20 | 20/20 | 25.4 cm | 0.02 | `stand_steady-tre-flip_030840.mp4` |
| stand_steady ollie | 31257 | 2 | 20/20 | 20/20 | 20/20 | 16.7 cm | 0.01 | `stand_steady-ollie_031257.mp4` |
| stand_steady tre flip | 31257 | 2 | 20/20 | 20/20 | 20/20 | 25.4 cm | 0.02 | `stand_steady-tre-flip_031257.mp4` |
| stand_steady ollie | 31675 | 2 | 20/20 | 20/20 | 20/20 | 16.7 cm | 0.01 | `stand_steady-ollie_031675.mp4` |
| stand_steady tre flip | 31675 | 2 | 20/20 | 20/20 | 20/20 | 25.4 cm | 0.02 | `stand_steady-tre-flip_031675.mp4` |
| stand_steady ollie | 32089 | 2 | 20/20 | 20/20 | 20/20 | 16.9 cm | 0.01 | `stand_steady-ollie_032089.mp4` |
| stand_steady tre flip | 32089 | 2 | 20/20 | 20/20 | 20/20 | 25.4 cm | 0.02 | `stand_steady-tre-flip_032089.mp4` |
| stand_steady ollie | 32486 | 2 | 20/20 | 20/20 | 20/20 | 16.7 cm | 0.01 | `stand_steady-ollie_032486.mp4` |
| stand_steady tre flip | 32486 | 2 | 20/20 | 20/20 | 20/20 | 25.4 cm | 0.02 | `stand_steady-tre-flip_032486.mp4` |
| stand_steady ollie | 32882 | 2 | 20/20 | 20/20 | 20/20 | 17.0 cm | 0.01 | `stand_steady-ollie_032882.mp4` |
| stand_steady tre flip | 32882 | 2 | 20/20 | 20/20 | 20/20 | 25.5 cm | 0.02 | `stand_steady-tre-flip_032882.mp4` |
| stand_steady ollie | 33281 | 2 | 20/20 | 20/20 | 20/20 | 17.0 cm | 0.01 | `stand_steady-ollie_033281.mp4` |
| stand_steady tre flip | 33281 | 2 | 20/20 | 20/20 | 20/20 | 25.2 cm | 0.02 | `stand_steady-tre-flip_033281.mp4` |
| stand_steady ollie | 33678 | 2 | 20/20 | 20/20 | 20/20 | 16.9 cm | 0.01 | `stand_steady-ollie_033678.mp4` |
| stand_steady tre flip | 33678 | 2 | 20/20 | 20/20 | 20/20 | 25.0 cm | 0.03 | `stand_steady-tre-flip_033678.mp4` |
| stand_steady ollie | 34073 | 2 | 20/20 | 20/20 | 20/20 | 16.9 cm | 0.01 | `stand_steady-ollie_034073.mp4` |
| stand_steady tre flip | 34073 | 2 | 20/20 | 20/20 | 20/20 | 25.0 cm | 0.03 | `stand_steady-tre-flip_034073.mp4` |
| stand_steady ollie | 34469 | 2 | 20/20 | 20/20 | 20/20 | 16.8 cm | 0.01 | `stand_steady-ollie_034469.mp4` |
| stand_steady tre flip | 34469 | 2 | 20/20 | 20/20 | 20/20 | 25.2 cm | 0.03 | `stand_steady-tre-flip_034469.mp4` |
| stand_steady ollie | 34866 | 2 | 20/20 | 20/20 | 20/20 | 16.9 cm | 0.01 | `stand_steady-ollie_034866.mp4` |
| stand_steady tre flip | 34866 | 2 | 20/20 | 20/20 | 20/20 | 25.3 cm | 0.03 | `stand_steady-tre-flip_034866.mp4` |
| stand_steady ollie | 35263 | 2 | 20/20 | 20/20 | 20/20 | 16.7 cm | 0.01 | `stand_steady-ollie_035263.mp4` |
| stand_steady tre flip | 35263 | 2 | 20/20 | 20/20 | 20/20 | 25.5 cm | 0.03 | `stand_steady-tre-flip_035263.mp4` |
| stand_steady ollie | 35659 | 2 | 20/20 | 20/20 | 20/20 | 16.8 cm | 0.01 | `stand_steady-ollie_035659.mp4` |
| stand_steady tre flip | 35659 | 2 | 20/20 | 20/20 | 20/20 | 25.4 cm | 0.03 | `stand_steady-tre-flip_035659.mp4` |
| stand_steady ollie | 35981 | 2 | 20/20 | 20/20 | 20/20 | 16.9 cm | 0.01 | `stand_steady-ollie_035981.mp4` |
| stand_steady tre flip | 35981 | 2 | 20/20 | 20/20 | 20/20 | 25.3 cm | 0.03 | `stand_steady-tre-flip_035981.mp4` |
| sturdy ollie | 36222 | 2 | 20/20 | 20/20 | 20/20 | 16.8 cm | 0.01 | `sturdy-ollie_036222.mp4` |
| sturdy tre flip | 36222 | 2 | 20/20 | 20/20 | 20/20 | 25.2 cm | 0.03 | `sturdy-tre-flip_036222.mp4` |
| sturdy ollie | 36629 | 2 | 20/20 | 20/20 | 20/20 | 16.8 cm | 0.01 | `sturdy-ollie_036629.mp4` |
| sturdy tre flip | 36629 | 2 | 20/20 | 20/20 | 20/20 | 25.3 cm | 0.03 | `sturdy-tre-flip_036629.mp4` |
| sturdy ollie | 37038 | 2 | 20/20 | 20/20 | 20/20 | 16.8 cm | 0.01 | `sturdy-ollie_037038.mp4` |
| sturdy tre flip | 37038 | 2 | 20/20 | 20/20 | 20/20 | 25.4 cm | 0.03 | `sturdy-tre-flip_037038.mp4` |
| sturdy ollie | 37443 | 2 | 20/20 | 20/20 | 20/20 | 16.7 cm | 0.01 | `sturdy-ollie_037443.mp4` |
| sturdy tre flip | 37443 | 2 | 20/20 | 20/20 | 20/20 | 25.5 cm | 0.03 | `sturdy-tre-flip_037443.mp4` |
| sturdy ollie | 37851 | 2 | 20/20 | 20/20 | 20/20 | 16.5 cm | 0.01 | `sturdy-ollie_037851.mp4` |
| sturdy tre flip | 37851 | 2 | 20/20 | 20/20 | 20/20 | 25.4 cm | 0.03 | `sturdy-tre-flip_037851.mp4` |
| sturdy ollie | 38258 | 2 | 20/20 | 20/20 | 20/20 | 16.5 cm | 0.01 | `sturdy-ollie_038258.mp4` |
| sturdy tre flip | 38258 | 2 | 20/20 | 20/20 | 20/20 | 25.5 cm | 0.03 | `sturdy-tre-flip_038258.mp4` |
| sturdy ollie | 38665 | 2 | 20/20 | 20/20 | 20/20 | 16.6 cm | 0.01 | `sturdy-ollie_038665.mp4` |
| sturdy tre flip | 38665 | 2 | 20/20 | 20/20 | 20/20 | 25.4 cm | 0.03 | `sturdy-tre-flip_038665.mp4` |
| sturdy ollie | 39071 | 2 | 20/20 | 20/20 | 20/20 | 16.6 cm | 0.01 | `sturdy-ollie_039071.mp4` |
| sturdy tre flip | 39071 | 2 | 20/20 | 20/20 | 20/20 | 25.4 cm | 0.02 | `sturdy-tre-flip_039071.mp4` |
| sturdy ollie | 39478 | 2 | 20/20 | 20/20 | 20/20 | 16.8 cm | 0.01 | `sturdy-ollie_039478.mp4` |
| sturdy tre flip | 39478 | 2 | 20/20 | 20/20 | 20/20 | 25.4 cm | 0.03 | `sturdy-tre-flip_039478.mp4` |
| sturdy ollie | 39886 | 2 | 20/20 | 20/20 | 20/20 | 17.0 cm | 0.01 | `sturdy-ollie_039886.mp4` |
| sturdy tre flip | 39886 | 2 | 20/20 | 20/20 | 20/20 | 25.4 cm | 0.04 | `sturdy-tre-flip_039886.mp4` |
| sturdy ollie | 40294 | 2 | 20/20 | 20/20 | 20/20 | 16.9 cm | 0.02 | `sturdy-ollie_040294.mp4` |
| sturdy tre flip | 40294 | 2 | 20/20 | 20/20 | 20/20 | 25.3 cm | 0.04 | `sturdy-tre-flip_040294.mp4` |
| sturdy ollie | 40700 | 2 | 20/20 | 20/20 | 20/20 | 16.8 cm | 0.02 | `sturdy-ollie_040700.mp4` |
| sturdy tre flip | 40700 | 2 | 20/20 | 20/20 | 20/20 | 25.1 cm | 0.05 | `sturdy-tre-flip_040700.mp4` |
| sturdy ollie | 41108 | 2 | 20/20 | 20/20 | 20/20 | 16.8 cm | 0.02 | `sturdy-ollie_041108.mp4` |
| sturdy tre flip | 41108 | 2 | 20/20 | 20/20 | 20/20 | 25.1 cm | 0.04 | `sturdy-tre-flip_041108.mp4` |
| sturdy ollie | 41515 | 2 | 20/20 | 20/20 | 20/20 | 16.9 cm | 0.02 | `sturdy-ollie_041515.mp4` |
| sturdy tre flip | 41515 | 2 | 20/20 | 20/20 | 20/20 | 24.8 cm | 0.04 | `sturdy-tre-flip_041515.mp4` |
| sturdy ollie | 41919 | 2 | 20/20 | 20/20 | 20/20 | 16.8 cm | 0.01 | `sturdy-ollie_041919.mp4` |
| sturdy tre flip | 41919 | 2 | 20/20 | 20/20 | 20/20 | 24.9 cm | 0.03 | `sturdy-tre-flip_041919.mp4` |
| down_a ollie | 400 | 2 | 10/10 | 10/10 | 10/10 | 16.8 cm | 0.02 | not filmed |
| down_a tre flip | 400 | 2 | 10/10 | 10/10 | 10/10 | 25.3 cm | 0.04 | not filmed |
| down_a ollie down 1 | 400 | 2 | 7/10 | 7/10 | 10/10 | 17.3 cm | 0.04 | not filmed |
| down_a ollie down 2 | 400 | 2 | 0/10 | 0/10 | 10/10 | 17.5 cm | fell | not filmed |
| down_a ollie down 3 | 400 | 2 | 0/10 | 0/10 | 10/10 | 16.6 cm | fell | not filmed |
| down_a tre flip down 1 | 400 | 2 | 0/10 | 0/10 | 10/10 | 25.2 cm | fell | not filmed |
| down_a tre flip down 2 | 400 | 2 | 0/10 | 0/10 | 10/10 | 25.5 cm | fell | not filmed |
| down_a tre flip down 3 | 400 | 2 | 0/10 | 0/10 | 10/10 | 25.3 cm | fell | not filmed |
| down_a ollie | 790 | 2 | 0/10 | 0/10 | 10/10 | 2.8 cm | fell | not filmed |
| down_a tre flip | 790 | 2 | 0/10 | 0/10 | 9/10 | 17.3 cm | fell | not filmed |
| down_a ollie down 1 | 790 | 2 | 0/10 | 0/10 | 10/10 | 2.3 cm | fell | not filmed |
| down_a ollie down 2 | 790 | 2 | 0/10 | 0/10 | 10/10 | 2.8 cm | fell | not filmed |
| down_b ollie | 267 | 2 | 10/10 | 10/10 | 10/10 | 17.3 cm | 0.01 | not filmed |
| down_b tre flip | 267 | 2 | 10/10 | 10/10 | 10/10 | 23.6 cm | 0.03 | not filmed |
| down_b ollie down 1 | 267 | 2 | 6/10 | 6/10 | 10/10 | 17.9 cm | 0.12 | not filmed |
| down_b ollie down 2 | 267 | 2 | 0/10 | 0/10 | 10/10 | 17.5 cm | fell | not filmed |
| down_b ollie down 3 | 267 | 2 | 0/10 | 0/10 | 10/10 | 18.5 cm | fell | not filmed |
| down_b tre flip down 1 | 267 | 2 | 0/10 | 0/10 | 10/10 | 24.3 cm | fell | not filmed |
| down_b tre flip down 2 | 267 | 2 | 0/10 | 0/10 | 10/10 | 23.5 cm | fell | not filmed |
| down_b tre flip down 3 | 267 | 2 | 0/10 | 0/10 | 10/10 | 23.3 cm | fell | not filmed |
| down_a ollie down 3 | 790 | 2 | 0/10 | 0/10 | 10/10 | 3.8 cm | fell | not filmed |
| down_a tre flip down 1 | 790 | 2 | 0/10 | 0/10 | 10/10 | 28.0 cm | fell | not filmed |
| down_a tre flip down 2 | 790 | 2 | 0/10 | 0/10 | 10/10 | 27.6 cm | fell | not filmed |
| down_a tre flip down 3 | 790 | 2 | 0/10 | 0/10 | 10/10 | 26.8 cm | fell | not filmed |
| down_a ollie | 1125 | 2 | 4/10 | 5/10 | 10/10 | 8.3 cm | 0.03 | not filmed |
| down_a tre flip | 1125 | 2 | 0/10 | 0/10 | 10/10 | 26.1 cm | fell | not filmed |
| down_a ollie down 1 | 1125 | 2 | 5/10 | 6/10 | 10/10 | 15.0 cm | 0.04 | not filmed |
| down_a ollie down 2 | 1125 | 2 | 0/10 | 0/10 | 10/10 | 17.6 cm | fell | not filmed |
| down_a ollie down 3 | 1125 | 2 | 0/10 | 0/10 | 10/10 | 18.1 cm | fell | not filmed |
| down_a tre flip down 1 | 1125 | 2 | 0/10 | 0/10 | 10/10 | 26.2 cm | fell | not filmed |
| down_a tre flip down 2 | 1125 | 2 | 0/10 | 0/10 | 10/10 | 26.4 cm | fell | not filmed |
| down_a tre flip down 3 | 1125 | 2 | 0/10 | 0/10 | 10/10 | 26.5 cm | fell | not filmed |
| down_a ollie | 1463 | 2 | 4/10 | 5/10 | 10/10 | 10.2 cm | 0.02 | not filmed |
| down_a tre flip | 1463 | 2 | 0/10 | 0/10 | 10/10 | 24.9 cm | fell | not filmed |
| down_a ollie down 1 | 1463 | 2 | 2/10 | 4/10 | 10/10 | 16.2 cm | 0.07 | not filmed |
| down_a ollie down 2 | 1463 | 2 | 1/10 | 4/10 | 10/10 | 17.9 cm | 0.06 | not filmed |
| down_a ollie down 3 | 1463 | 2 | 0/10 | 1/10 | 10/10 | 18.5 cm | 0.36 | not filmed |
| down_a tre flip down 1 | 1463 | 2 | 0/10 | 0/10 | 10/10 | 26.2 cm | fell | not filmed |
| down_a tre flip down 2 | 1463 | 2 | 0/10 | 0/10 | 10/10 | 25.7 cm | fell | not filmed |
| down_a tre flip down 3 | 1463 | 2 | 0/10 | 0/10 | 10/10 | 24.9 cm | fell | not filmed |
| down_b ollie | 586 | 2 | 6/10 | 6/10 | 10/10 | 11.1 cm | 0.02 | not filmed |
| down_b tre flip | 586 | 2 | 5/10 | 5/10 | 10/10 | 25.4 cm | 0.05 | not filmed |
| down_a ollie | 1800 | 2 | 7/10 | 7/10 | 10/10 | 14.1 cm | 0.02 | not filmed |
| down_a tre flip | 1800 | 2 | 0/10 | 0/10 | 10/10 | 23.8 cm | fell | not filmed |
| down_a ollie down 1 | 1800 | 2 | 0/10 | 1/10 | 10/10 | 17.9 cm | 0.33 | not filmed |
| down_a ollie down 2 | 1800 | 2 | 3/10 | 4/10 | 10/10 | 17.9 cm | 0.01 | not filmed |
| down_a ollie down 3 | 1800 | 2 | 0/10 | 0/10 | 10/10 | 19.0 cm | fell | not filmed |
| down_a tre flip down 1 | 1800 | 2 | 0/10 | 0/10 | 10/10 | 24.6 cm | fell | not filmed |
| down_a tre flip down 2 | 1800 | 2 | 0/10 | 0/10 | 10/10 | 24.6 cm | fell | not filmed |
| down_a tre flip down 3 | 1800 | 2 | 0/10 | 0/10 | 10/10 | 23.9 cm | fell | not filmed |
| down_a ollie | 2136 | 2 | 6/10 | 7/10 | 10/10 | 15.4 cm | 0.01 | not filmed |
| down_a tre flip | 2136 | 2 | 0/10 | 0/10 | 10/10 | 24.4 cm | fell | not filmed |
| down_a ollie down 1 | 2136 | 2 | 1/10 | 0/10 | 10/10 | 17.9 cm | fell | not filmed |
| down_a ollie down 2 | 2136 | 2 | 2/10 | 3/10 | 10/10 | 18.5 cm | 0.02 | not filmed |
| down_a ollie down 3 | 2136 | 2 | 1/10 | 2/10 | 10/10 | 19.4 cm | 0.14 | not filmed |
| down_a tre flip down 1 | 2136 | 2 | 0/10 | 0/10 | 10/10 | 24.4 cm | fell | not filmed |
| down_a tre flip down 2 | 2136 | 2 | 0/10 | 0/10 | 10/10 | 24.6 cm | fell | not filmed |
| down_a tre flip down 3 | 2136 | 2 | 0/10 | 0/10 | 10/10 | 24.3 cm | fell | not filmed |
| down_b ollie down 1 | 586 | 2 | 2/10 | 3/10 | 10/10 | 15.4 cm | 0.04 | not filmed |
| down_b ollie down 2 | 586 | 2 | 0/10 | 0/10 | 10/10 | 17.4 cm | fell | not filmed |
| down_b ollie down 3 | 586 | 2 | 0/10 | 0/10 | 10/10 | 16.8 cm | fell | not filmed |
| down_b tre flip down 1 | 586 | 2 | 7/10 | 9/10 | 10/10 | 25.3 cm | 0.05 | not filmed |
| down_b tre flip down 2 | 586 | 2 | 0/10 | 1/10 | 10/10 | 25.6 cm | 0.04 | not filmed |
| down_b tre flip down 3 | 586 | 2 | 0/10 | 0/10 | 10/10 | 25.8 cm | fell | not filmed |
| down_a ollie | 2467 | 2 | 9/10 | 9/10 | 10/10 | 14.7 cm | 0.01 | not filmed |
| down_a tre flip | 2467 | 2 | 0/10 | 0/10 | 10/10 | 23.8 cm | fell | not filmed |
| down_a ollie down 1 | 2467 | 2 | 6/10 | 7/10 | 10/10 | 17.1 cm | 0.04 | not filmed |
| down_a ollie down 2 | 2467 | 2 | 5/10 | 8/10 | 10/10 | 17.8 cm | 0.04 | not filmed |
| down_a ollie down 3 | 2467 | 2 | 1/10 | 4/10 | 10/10 | 18.3 cm | 0.04 | not filmed |
| down_a tre flip down 1 | 2467 | 2 | 0/10 | 0/10 | 10/10 | 23.5 cm | fell | not filmed |
| down_a tre flip down 2 | 2467 | 2 | 0/10 | 0/10 | 10/10 | 23.3 cm | fell | not filmed |
| down_a tre flip down 3 | 2467 | 2 | 0/10 | 0/10 | 10/10 | 23.1 cm | fell | not filmed |
| down_b ollie | 919 | 2 | 8/10 | 9/10 | 10/10 | 12.6 cm | 0.01 | not filmed |
| down_b tre flip | 919 | 2 | 3/10 | 3/10 | 10/10 | 25.8 cm | 0.08 | not filmed |
| down_b ollie down 1 | 919 | 2 | 5/10 | 4/10 | 10/10 | 17.3 cm | 0.04 | not filmed |
| down_b ollie down 2 | 919 | 2 | 0/10 | 0/10 | 10/10 | 18.8 cm | fell | not filmed |
| down_b ollie down 3 | 919 | 2 | 0/10 | 0/10 | 10/10 | 18.6 cm | fell | not filmed |
| down_b tre flip down 1 | 919 | 2 | 3/10 | 7/10 | 10/10 | 25.4 cm | 0.03 | not filmed |
| down_b tre flip down 2 | 919 | 2 | 0/10 | 4/10 | 10/10 | 25.9 cm | 0.02 | not filmed |
| down_b tre flip down 3 | 919 | 2 | 0/10 | 1/10 | 10/10 | 25.9 cm | 0.02 | not filmed |
| down_a ollie | 2786 | 2 | 8/10 | 8/10 | 10/10 | 14.4 cm | 0.02 | not filmed |
| down_a tre flip | 2786 | 2 | 0/10 | 0/10 | 10/10 | 23.2 cm | fell | not filmed |
| down_a ollie down 1 | 2786 | 2 | 6/10 | 8/10 | 10/10 | 16.5 cm | 0.03 | not filmed |
| down_a ollie down 2 | 2786 | 2 | 4/10 | 8/10 | 10/10 | 17.7 cm | 0.02 | not filmed |
| down_a ollie down 3 | 2786 | 2 | 3/10 | 5/10 | 10/10 | 18.3 cm | 0.03 | not filmed |
| down_a tre flip down 1 | 2786 | 2 | 0/10 | 0/10 | 10/10 | 22.9 cm | fell | not filmed |
| down_a tre flip down 2 | 2786 | 2 | 0/10 | 0/10 | 10/10 | 23.3 cm | fell | not filmed |
| down_a tre flip down 3 | 2786 | 2 | 0/10 | 0/10 | 10/10 | 23.1 cm | fell | not filmed |
| down_a ollie | 3105 | 2 | 8/10 | 8/10 | 10/10 | 14.8 cm | 0.01 | not filmed |
| down_a tre flip | 3105 | 2 | 0/10 | 0/10 | 10/10 | 22.6 cm | fell | not filmed |
| down_a ollie down 1 | 3105 | 2 | 9/10 | 9/10 | 10/10 | 16.7 cm | 0.02 | not filmed |
| down_a ollie down 2 | 3105 | 2 | 8/10 | 8/10 | 10/10 | 17.9 cm | 0.02 | not filmed |
| down_a ollie down 3 | 3105 | 2 | 3/10 | 5/10 | 10/10 | 18.1 cm | 0.02 | not filmed |
| down_a tre flip down 1 | 3105 | 2 | 0/10 | 0/10 | 10/10 | 23.3 cm | fell | not filmed |
| down_a tre flip down 2 | 3105 | 2 | 0/10 | 0/10 | 10/10 | 23.2 cm | fell | not filmed |
| down_a tre flip down 3 | 3105 | 2 | 0/10 | 0/10 | 10/10 | 23.8 cm | fell | not filmed |
| down_c ollie | 215 | 2 | 9/10 | 9/10 | 10/10 | 8.7 cm | 0.02 | not filmed |
| down_c tre flip | 215 | 2 | 7/10 | 8/10 | 10/10 | 24.8 cm | 0.04 | not filmed |
| down_c ollie down 1 | 215 | 2 | 7/10 | 8/10 | 10/10 | 14.2 cm | 0.05 | not filmed |
| down_c ollie down 2 | 215 | 2 | 2/10 | 6/10 | 10/10 | 15.3 cm | 0.04 | not filmed |
| down_c ollie down 3 | 215 | 2 | 0/10 | 0/10 | 10/10 | 16.0 cm | fell | not filmed |
| down_c tre flip down 1 | 215 | 2 | 0/10 | 0/10 | 10/10 | 25.1 cm | fell | not filmed |
| down_c tre flip down 2 | 215 | 2 | 0/10 | 0/10 | 10/10 | 25.3 cm | fell | not filmed |
| down_c tre flip down 3 | 215 | 2 | 0/10 | 0/10 | 10/10 | 25.1 cm | fell | not filmed |
| down_a ollie | 3424 | 2 | 10/10 | 10/10 | 10/10 | 15.4 cm | 0.01 | not filmed |
| down_a tre flip | 3424 | 2 | 0/10 | 0/10 | 10/10 | 23.5 cm | fell | not filmed |
| down_a ollie down 1 | 3424 | 2 | 8/10 | 8/10 | 10/10 | 17.9 cm | 0.02 | not filmed |
| down_a ollie down 2 | 3424 | 2 | 7/10 | 8/10 | 10/10 | 18.7 cm | 0.02 | not filmed |
| down_a ollie down 3 | 3424 | 2 | 6/10 | 8/10 | 10/10 | 19.1 cm | 0.03 | not filmed |
| down_a tre flip down 1 | 3424 | 2 | 0/10 | 0/10 | 10/10 | 23.5 cm | fell | not filmed |
| down_a tre flip down 2 | 3424 | 2 | 0/10 | 0/10 | 10/10 | 23.8 cm | fell | not filmed |
| down_a tre flip down 3 | 3424 | 2 | 0/10 | 0/10 | 10/10 | 23.8 cm | fell | not filmed |
| down_c ollie | 531 | 2 | 10/10 | 10/10 | 10/10 | 12.9 cm | 0.01 | not filmed |
| down_c tre flip | 531 | 2 | 10/10 | 10/10 | 10/10 | 24.5 cm | 0.04 | not filmed |
| down_c ollie down 1 | 531 | 2 | 8/10 | 10/10 | 10/10 | 15.0 cm | 0.01 | not filmed |
| down_c ollie down 2 | 531 | 2 | 3/10 | 10/10 | 10/10 | 15.8 cm | 0.01 | not filmed |
| down_c ollie down 3 | 531 | 2 | 3/10 | 6/10 | 10/10 | 15.9 cm | 0.02 | not filmed |
| down_c tre flip down 1 | 531 | 2 | 5/10 | 8/10 | 10/10 | 25.0 cm | 0.04 | not filmed |
| down_c tre flip down 2 | 531 | 2 | 0/10 | 4/10 | 10/10 | 25.0 cm | 0.02 | not filmed |
| down_c tre flip down 3 | 531 | 2 | 0/10 | 0/10 | 10/10 | 25.0 cm | fell | not filmed |
| down_c ollie | 848 | 2 | 10/10 | 10/10 | 10/10 | 13.0 cm | 0.02 | not filmed |
| down_c tre flip | 848 | 2 | 10/10 | 10/10 | 10/10 | 24.9 cm | 0.03 | not filmed |
| down_c ollie down 1 | 848 | 2 | 7/10 | 10/10 | 10/10 | 15.9 cm | 0.01 | not filmed |
| down_c ollie down 2 | 848 | 2 | 4/10 | 10/10 | 10/10 | 16.1 cm | 0.01 | not filmed |
| down_c ollie down 3 | 848 | 2 | 4/10 | 8/10 | 10/10 | 16.0 cm | 0.02 | not filmed |
| down_c tre flip down 1 | 848 | 2 | 4/10 | 8/10 | 10/10 | 25.1 cm | 0.03 | not filmed |
| down_c tre flip down 2 | 848 | 2 | 0/10 | 3/10 | 10/10 | 25.0 cm | 0.03 | not filmed |
| down_c tre flip down 3 | 848 | 2 | 0/10 | 0/10 | 10/10 | 24.9 cm | fell | not filmed |
| down_d ollie | 216 | 2 | 10/10 | 10/10 | 10/10 | 10.1 cm | 0.01 | not filmed |
| down_d tre flip | 216 | 2 | 7/10 | 6/10 | 10/10 | 24.0 cm | 0.15 | not filmed |
| down_d ollie down 1 | 216 | 2 | 7/10 | 9/10 | 10/10 | 14.7 cm | 0.02 | not filmed |
| down_d ollie down 2 | 216 | 2 | 4/10 | 9/10 | 10/10 | 15.9 cm | 0.01 | not filmed |
| down_c ollie | 1176 | 2 | 10/10 | 10/10 | 10/10 | 13.0 cm | 0.01 | not filmed |
| down_c tre flip | 1176 | 2 | 10/10 | 10/10 | 10/10 | 24.6 cm | 0.03 | not filmed |
| down_c ollie down 1 | 1176 | 2 | 8/10 | 10/10 | 10/10 | 15.8 cm | 0.01 | not filmed |
| down_c ollie down 2 | 1176 | 2 | 5/10 | 10/10 | 10/10 | 15.8 cm | 0.01 | not filmed |
| down_c ollie down 3 | 1176 | 2 | 3/10 | 6/10 | 10/10 | 15.7 cm | 0.02 | not filmed |
| down_c tre flip down 1 | 1176 | 2 | 5/10 | 9/10 | 10/10 | 24.6 cm | 0.03 | not filmed |
| down_c tre flip down 2 | 1176 | 2 | 0/10 | 6/10 | 10/10 | 24.7 cm | 0.05 | not filmed |
| down_c tre flip down 3 | 1176 | 2 | 0/10 | 2/10 | 10/10 | 25.1 cm | 0.04 | not filmed |
| down_d ollie down 3 | 216 | 2 | 3/10 | 6/10 | 10/10 | 16.2 cm | 0.01 | not filmed |
| down_d tre flip down 1 | 216 | 2 | 4/10 | 6/10 | 10/10 | 24.9 cm | 0.03 | not filmed |
| down_d tre flip down 2 | 216 | 2 | 0/10 | 2/10 | 10/10 | 24.9 cm | 0.02 | not filmed |
| down_d tre flip down 3 | 216 | 2 | 0/10 | 0/10 | 10/10 | 25.1 cm | fell | not filmed |
| down_d ollie | 558 | 2 | 10/10 | 10/10 | 10/10 | 11.3 cm | 0.02 | not filmed |
| down_d tre flip | 558 | 2 | 10/10 | 10/10 | 10/10 | 24.3 cm | 0.04 | not filmed |
| down_e ollie | 220 | 2 | 10/10 | 9/10 | 10/10 | 14.3 cm | 0.05 | not filmed |
| down_e tre flip | 220 | 2 | 6/10 | 6/10 | 10/10 | 23.5 cm | 0.04 | not filmed |
| down_e ollie down 1 | 220 | 2 | 10/10 | 10/10 | 10/10 | 14.5 cm | 0.02 | not filmed |
| down_e ollie down 2 | 220 | 2 | 10/10 | 10/10 | 10/10 | 14.6 cm | 0.01 | not filmed |
| down_e ollie down 3 | 220 | 2 | 8/10 | 9/10 | 10/10 | 14.9 cm | 0.01 | not filmed |
| down_e tre flip down 1 | 220 | 2 | 2/10 | 2/10 | 10/10 | 22.9 cm | 0.05 | not filmed |
| down_e tre flip down 2 | 220 | 2 | 3/10 | 3/10 | 10/10 | 22.9 cm | 0.05 | not filmed |
| down_e tre flip down 3 | 220 | 2 | 2/10 | 2/10 | 10/10 | 24.1 cm | 0.03 | not filmed |
| down_f ollie | 219 | 2 | 10/10 | 10/10 | 10/10 | 13.0 cm | 0.04 | not filmed |
| down_f tre flip | 219 | 2 | 10/10 | 10/10 | 10/10 | 24.1 cm | 0.04 | not filmed |
| down_f ollie down 1 | 219 | 2 | 10/10 | 10/10 | 10/10 | 14.7 cm | 0.02 | not filmed |
| down_f ollie down 2 | 219 | 2 | 10/10 | 10/10 | 10/10 | 14.8 cm | 0.01 | not filmed |
| down_f ollie down 3 | 219 | 2 | 10/10 | 10/10 | 10/10 | 14.9 cm | 0.01 | not filmed |
| down_f tre flip down 1 | 219 | 2 | 9/10 | 9/10 | 10/10 | 24.8 cm | 0.03 | not filmed |
| down_f tre flip down 2 | 219 | 2 | 7/10 | 6/10 | 10/10 | 25.1 cm | 0.04 | not filmed |
| down_f tre flip down 3 | 219 | 2 | 2/10 | 2/10 | 10/10 | 25.7 cm | 0.03 | not filmed |
| down_e ollie | 549 | 2 | 10/10 | 10/10 | 10/10 | 12.6 cm | 0.03 | not filmed |
| down_e tre flip | 549 | 2 | 8/10 | 8/10 | 10/10 | 24.0 cm | 0.08 | not filmed |
| down_e ollie down 1 | 549 | 2 | 10/10 | 10/10 | 10/10 | 14.9 cm | 0.01 | not filmed |
| down_e ollie down 2 | 549 | 2 | 9/10 | 10/10 | 10/10 | 14.7 cm | 0.01 | not filmed |
| down_e ollie down 3 | 549 | 2 | 9/10 | 10/10 | 10/10 | 15.1 cm | 0.01 | not filmed |
| down_e tre flip down 1 | 549 | 2 | 9/10 | 9/10 | 10/10 | 24.9 cm | 0.02 | not filmed |
| down_e tre flip down 2 | 549 | 2 | 5/10 | 5/10 | 10/10 | 25.1 cm | 0.02 | not filmed |
| down_f ollie | 556 | 2 | 10/10 | 10/10 | 10/10 | 14.1 cm | 0.01 | not filmed |
| down_f tre flip | 556 | 2 | 9/10 | 10/10 | 10/10 | 24.1 cm | 0.06 | not filmed |
| down_f ollie down 1 | 556 | 2 | 10/10 | 10/10 | 10/10 | 14.9 cm | 0.01 | not filmed |
| down_e tre flip down 3 | 549 | 2 | 3/10 | 3/10 | 10/10 | 24.9 cm | 0.02 | not filmed |
| down_f ollie down 2 | 556 | 2 | 10/10 | 10/10 | 10/10 | 14.9 cm | 0.01 | not filmed |
| down_f ollie down 3 | 556 | 2 | 7/10 | 10/10 | 10/10 | 15.5 cm | 0.01 | not filmed |
| down_f tre flip down 1 | 556 | 2 | 10/10 | 10/10 | 10/10 | 24.2 cm | 0.02 | not filmed |
| down_f tre flip down 2 | 556 | 2 | 7/10 | 7/10 | 10/10 | 24.4 cm | 0.02 | not filmed |
| down_f tre flip down 3 | 556 | 2 | 4/10 | 5/10 | 10/10 | 24.5 cm | 0.04 | not filmed |
| down_e ollie | 866 | 2 | 10/10 | 10/10 | 10/10 | 11.7 cm | 0.03 | not filmed |
| down_e tre flip | 866 | 2 | 7/10 | 7/10 | 10/10 | 24.3 cm | 0.03 | not filmed |
| down_e ollie down 1 | 866 | 2 | 10/10 | 10/10 | 10/10 | 14.3 cm | 0.01 | not filmed |
| down_e ollie down 2 | 866 | 2 | 10/10 | 10/10 | 10/10 | 14.2 cm | 0.01 | not filmed |
| down_e ollie down 3 | 866 | 2 | 7/10 | 7/10 | 10/10 | 14.5 cm | 0.01 | not filmed |
| down_e tre flip down 1 | 866 | 2 | 8/10 | 8/10 | 10/10 | 24.8 cm | 0.03 | not filmed |
| down_e tre flip down 2 | 866 | 2 | 7/10 | 7/10 | 10/10 | 24.7 cm | 0.03 | not filmed |
| down_e tre flip down 3 | 866 | 2 | 3/10 | 3/10 | 10/10 | 25.1 cm | 0.04 | not filmed |
| down_f ollie | 895 | 2 | 10/10 | 10/10 | 10/10 | 13.7 cm | 0.02 | not filmed |
| down_f tre flip | 895 | 2 | 9/10 | 10/10 | 10/10 | 24.7 cm | 0.05 | not filmed |
| down_f ollie down 1 | 895 | 2 | 10/10 | 10/10 | 10/10 | 14.8 cm | 0.02 | not filmed |
| down_f ollie down 2 | 895 | 2 | 9/10 | 10/10 | 10/10 | 14.6 cm | 0.02 | not filmed |
| down_f ollie down 3 | 895 | 2 | 9/10 | 9/10 | 10/10 | 14.8 cm | 0.02 | not filmed |
| down_f tre flip down 1 | 895 | 2 | 10/10 | 10/10 | 10/10 | 24.6 cm | 0.03 | not filmed |
| down_f tre flip down 2 | 895 | 2 | 10/10 | 10/10 | 10/10 | 24.9 cm | 0.02 | not filmed |
| down_f tre flip down 3 | 895 | 2 | 8/10 | 8/10 | 10/10 | 25.0 cm | 0.04 | not filmed |
| down_e ollie | 1182 | 2 | 10/10 | 10/10 | 10/10 | 12.5 cm | 0.02 | not filmed |
| down_e tre flip | 1182 | 2 | 8/10 | 8/10 | 10/10 | 24.5 cm | 0.04 | not filmed |
| down_e ollie down 1 | 1182 | 2 | 10/10 | 10/10 | 10/10 | 14.5 cm | 0.01 | not filmed |
| down_e ollie down 2 | 1182 | 2 | 10/10 | 10/10 | 10/10 | 14.3 cm | 0.01 | not filmed |
| down_e ollie down 3 | 1182 | 2 | 10/10 | 10/10 | 10/10 | 14.5 cm | 0.01 | not filmed |
| down_e tre flip down 1 | 1182 | 2 | 10/10 | 10/10 | 10/10 | 24.8 cm | 0.03 | not filmed |
| down_e tre flip down 2 | 1182 | 2 | 9/10 | 9/10 | 10/10 | 24.9 cm | 0.02 | not filmed |
| down_e tre flip down 3 | 1182 | 2 | 6/10 | 6/10 | 10/10 | 25.2 cm | 0.02 | not filmed |
| down_f ollie | 1233 | 2 | 10/10 | 10/10 | 10/10 | 13.8 cm | 0.03 | not filmed |
| down_f tre flip | 1233 | 2 | 10/10 | 10/10 | 10/10 | 24.3 cm | 0.05 | not filmed |
| down_f ollie down 1 | 1233 | 2 | 10/10 | 10/10 | 10/10 | 14.6 cm | 0.02 | not filmed |
| down_f ollie down 2 | 1233 | 2 | 10/10 | 10/10 | 10/10 | 14.5 cm | 0.01 | not filmed |
| down_f ollie down 3 | 1233 | 2 | 7/10 | 10/10 | 10/10 | 14.8 cm | 0.02 | not filmed |
| down_f tre flip down 1 | 1233 | 2 | 10/10 | 10/10 | 10/10 | 24.5 cm | 0.02 | not filmed |
| down_f tre flip down 2 | 1233 | 2 | 9/10 | 9/10 | 10/10 | 24.5 cm | 0.02 | not filmed |
| down_f tre flip down 3 | 1233 | 2 | 5/10 | 5/10 | 10/10 | 24.6 cm | 0.04 | not filmed |
| down_f ollie | 1571 | 2 | 10/10 | 10/10 | 10/10 | 14.0 cm | 0.03 | not filmed |
| down_f tre flip | 1571 | 2 | 9/10 | 9/10 | 10/10 | 24.7 cm | 0.04 | not filmed |
| down_f ollie down 1 | 1571 | 2 | 10/10 | 10/10 | 10/10 | 14.6 cm | 0.01 | not filmed |
| down_f ollie down 2 | 1571 | 2 | 10/10 | 10/10 | 10/10 | 15.0 cm | 0.01 | not filmed |
| down_f ollie down 3 | 1571 | 2 | 4/10 | 10/10 | 10/10 | 15.3 cm | 0.01 | not filmed |
| down_f tre flip down 1 | 1571 | 2 | 9/10 | 9/10 | 10/10 | 24.9 cm | 0.02 | not filmed |
| down_f tre flip down 2 | 1571 | 2 | 5/10 | 5/10 | 10/10 | 24.9 cm | 0.03 | not filmed |
| down_f tre flip down 3 | 1571 | 2 | 8/10 | 8/10 | 10/10 | 24.9 cm | 0.04 | not filmed |
| down_f ollie | 1906 | 2 | 10/10 | 10/10 | 10/10 | 14.0 cm | 0.04 | not filmed |
| down_f tre flip | 1906 | 2 | 9/10 | 9/10 | 10/10 | 24.6 cm | 0.05 | not filmed |
| down_f ollie down 1 | 1906 | 2 | 10/10 | 10/10 | 10/10 | 14.7 cm | 0.01 | not filmed |
| down_f ollie down 2 | 1906 | 2 | 10/10 | 10/10 | 10/10 | 15.0 cm | 0.01 | not filmed |
| down_f ollie down 3 | 1906 | 2 | 2/10 | 10/10 | 10/10 | 15.5 cm | 0.02 | not filmed |
| down_f tre flip down 1 | 1906 | 2 | 10/10 | 10/10 | 10/10 | 24.8 cm | 0.03 | not filmed |
| down_f tre flip down 2 | 1906 | 2 | 10/10 | 10/10 | 10/10 | 24.7 cm | 0.02 | not filmed |
| down_f tre flip down 3 | 1906 | 2 | 10/10 | 10/10 | 10/10 | 24.7 cm | 0.04 | not filmed |
| down_g ollie | 190 | 2 | 10/10 | 10/10 | 10/10 | 14.6 cm | 0.03 | not filmed |
| down_g tre flip | 190 | 2 | 10/10 | 10/10 | 10/10 | 25.1 cm | 0.03 | not filmed |
| down_g ollie down 1 | 190 | 2 | 10/10 | 10/10 | 10/10 | 15.3 cm | 0.01 | not filmed |
| down_g ollie down 2 | 190 | 2 | 10/10 | 10/10 | 10/10 | 15.5 cm | 0.01 | not filmed |
| down_g ollie down 3 | 190 | 2 | 10/10 | 10/10 | 10/10 | 15.5 cm | 0.01 | not filmed |
| down_g tre flip down 1 | 190 | 2 | 9/10 | 9/10 | 10/10 | 25.2 cm | 0.02 | not filmed |
| down_g tre flip down 2 | 190 | 2 | 8/10 | 8/10 | 10/10 | 25.3 cm | 0.02 | not filmed |
| down_g tre flip down 3 | 190 | 2 | 8/10 | 8/10 | 10/10 | 25.2 cm | 0.04 | not filmed |
| down_f ollie | 2245 | 2 | 10/10 | 10/10 | 10/10 | 13.7 cm | 0.03 | not filmed |
| down_f tre flip | 2245 | 2 | 9/10 | 9/10 | 10/10 | 24.0 cm | 0.03 | not filmed |
| down_f ollie down 1 | 2245 | 2 | 10/10 | 10/10 | 10/10 | 15.0 cm | 0.02 | not filmed |
| down_f ollie down 2 | 2245 | 2 | 10/10 | 10/10 | 10/10 | 15.2 cm | 0.01 | not filmed |
| down_f ollie down 3 | 2245 | 2 | 5/10 | 10/10 | 10/10 | 15.3 cm | 0.02 | not filmed |
| down_f tre flip down 1 | 2245 | 2 | 10/10 | 10/10 | 10/10 | 24.8 cm | 0.03 | not filmed |
| down_f tre flip down 2 | 2245 | 2 | 10/10 | 10/10 | 10/10 | 24.9 cm | 0.02 | not filmed |
| down_f tre flip down 3 | 2245 | 2 | 9/10 | 9/10 | 10/10 | 24.4 cm | 0.04 | not filmed |
| down_g ollie | 504 | 2 | 10/10 | 10/10 | 10/10 | 14.4 cm | 0.02 | not filmed |
| down_g tre flip | 504 | 2 | 10/10 | 10/10 | 10/10 | 24.9 cm | 0.02 | not filmed |
| down_g ollie down 1 | 504 | 2 | 10/10 | 10/10 | 10/10 | 14.8 cm | 0.02 | not filmed |
| down_g ollie down 2 | 504 | 2 | 10/10 | 10/10 | 10/10 | 15.0 cm | 0.02 | not filmed |
| down_g ollie down 3 | 504 | 2 | 10/10 | 10/10 | 10/10 | 15.1 cm | 0.01 | not filmed |
| down_g tre flip down 1 | 504 | 2 | 10/10 | 10/10 | 10/10 | 25.0 cm | 0.02 | not filmed |
| down_g tre flip down 2 | 504 | 2 | 5/10 | 5/10 | 10/10 | 25.1 cm | 0.02 | not filmed |
| down_g tre flip down 3 | 504 | 2 | 9/10 | 9/10 | 10/10 | 25.2 cm | 0.04 | not filmed |
| down_f ollie | 2582 | 2 | 10/10 | 10/10 | 10/10 | 14.2 cm | 0.03 | not filmed |
| down_f tre flip | 2582 | 2 | 10/10 | 10/10 | 10/10 | 24.8 cm | 0.05 | not filmed |
| down_f ollie down 1 | 2582 | 2 | 10/10 | 10/10 | 10/10 | 15.2 cm | 0.02 | not filmed |
| down_f ollie down 2 | 2582 | 2 | 10/10 | 10/10 | 10/10 | 15.3 cm | 0.01 | not filmed |
| down_f ollie down 3 | 2582 | 2 | 5/10 | 10/10 | 10/10 | 15.3 cm | 0.02 | not filmed |
| down_f tre flip down 1 | 2582 | 2 | 9/10 | 9/10 | 10/10 | 24.8 cm | 0.03 | not filmed |
| down_f tre flip down 2 | 2582 | 2 | 8/10 | 8/10 | 10/10 | 24.9 cm | 0.03 | not filmed |
| down_g ollie | 818 | 2 | 10/10 | 10/10 | 10/10 | 14.7 cm | 0.02 | not filmed |
| down_g tre flip | 818 | 2 | 10/10 | 10/10 | 10/10 | 25.1 cm | 0.03 | not filmed |
| down_g ollie down 1 | 818 | 2 | 10/10 | 10/10 | 10/10 | 14.8 cm | 0.04 | not filmed |
| down_g ollie down 2 | 818 | 2 | 10/10 | 10/10 | 10/10 | 15.1 cm | 0.01 | not filmed |
| down_g ollie down 3 | 818 | 2 | 10/10 | 10/10 | 10/10 | 15.2 cm | 0.03 | not filmed |
| down_g tre flip down 1 | 818 | 2 | 10/10 | 10/10 | 10/10 | 24.8 cm | 0.03 | not filmed |
| down_g tre flip down 2 | 818 | 2 | 9/10 | 10/10 | 10/10 | 25.3 cm | 0.02 | not filmed |
| down_g tre flip down 3 | 818 | 2 | 7/10 | 7/10 | 10/10 | 25.3 cm | 0.04 | not filmed |
| down_f tre flip down 3 | 2582 | 2 | 8/10 | 8/10 | 10/10 | 24.9 cm | 0.03 | not filmed |
| down_g ollie | 1132 | 2 | 10/10 | 10/10 | 10/10 | 14.7 cm | 0.01 | not filmed |
| down_g tre flip | 1132 | 2 | 10/10 | 10/10 | 10/10 | 24.9 cm | 0.04 | not filmed |
| down_g ollie down 1 | 1132 | 2 | 10/10 | 10/10 | 10/10 | 14.9 cm | 0.02 | not filmed |
| down_g ollie down 2 | 1132 | 2 | 10/10 | 10/10 | 10/10 | 15.0 cm | 0.02 | not filmed |
| down_g ollie down 3 | 1132 | 2 | 10/10 | 10/10 | 10/10 | 15.2 cm | 0.02 | not filmed |
| down_g tre flip down 1 | 1132 | 2 | 10/10 | 10/10 | 10/10 | 24.9 cm | 0.02 | not filmed |
| down_g tre flip down 2 | 1132 | 2 | 9/10 | 9/10 | 10/10 | 25.1 cm | 0.02 | not filmed |
| down_g tre flip down 3 | 1132 | 2 | 5/10 | 6/10 | 10/10 | 25.0 cm | 0.04 | not filmed |
| down_f ollie | 2922 | 2 | 10/10 | 10/10 | 10/10 | 14.0 cm | 0.02 | not filmed |
| down_f tre flip | 2922 | 2 | 10/10 | 10/10 | 10/10 | 24.8 cm | 0.04 | not filmed |
| down_f ollie down 1 | 2922 | 2 | 10/10 | 10/10 | 10/10 | 15.3 cm | 0.01 | not filmed |
| down_f ollie down 2 | 2922 | 2 | 10/10 | 10/10 | 10/10 | 15.3 cm | 0.02 | not filmed |
| down_h ollie | 214 | 2 | 10/10 | 10/10 | 10/10 | 14.8 cm | 0.02 | not filmed |
| down_h tre flip | 214 | 2 | 10/10 | 10/10 | 10/10 | 24.5 cm | 0.04 | not filmed |
| down_h ollie down 1 | 214 | 2 | 10/10 | 10/10 | 10/10 | 15.1 cm | 0.02 | not filmed |
| down_h ollie down 2 | 214 | 2 | 10/10 | 10/10 | 10/10 | 15.3 cm | 0.01 | not filmed |
| down_h ollie down 3 | 214 | 2 | 9/10 | 9/10 | 10/10 | 15.5 cm | 0.02 | not filmed |
| down_h tre flip down 1 | 214 | 2 | 9/10 | 10/10 | 10/10 | 24.5 cm | 0.03 | not filmed |
| down_h tre flip down 2 | 214 | 2 | 8/10 | 10/10 | 10/10 | 24.7 cm | 0.02 | not filmed |
| down_h tre flip down 3 | 214 | 2 | 8/10 | 8/10 | 10/10 | 24.6 cm | 0.03 | not filmed |
| down_i ollie | 193 | 2 | 10/10 | 10/10 | 10/10 | 13.6 cm | 0.01 | not filmed |
| down_i tre flip | 193 | 2 | 10/10 | 10/10 | 10/10 | 24.6 cm | 0.04 | not filmed |
| down_i ollie down 1 | 193 | 2 | 10/10 | 10/10 | 10/10 | 14.7 cm | 0.01 | not filmed |
| down_i ollie down 2 | 193 | 2 | 10/10 | 10/10 | 10/10 | 15.1 cm | 0.01 | not filmed |
| down_i ollie down 3 | 193 | 2 | 10/10 | 10/10 | 10/10 | 15.2 cm | 0.01 | not filmed |
| down_i tre flip down 1 | 193 | 2 | 9/10 | 9/10 | 10/10 | 24.9 cm | 0.02 | not filmed |
| down_i tre flip down 2 | 193 | 2 | 9/10 | 9/10 | 10/10 | 24.7 cm | 0.04 | not filmed |
| down_i tre flip down 3 | 193 | 2 | 6/10 | 6/10 | 10/10 | 24.8 cm | 0.03 | not filmed |
| down_h ollie | 552 | 2 | 10/10 | 10/10 | 10/10 | 14.7 cm | 0.01 | not filmed |
| down_h tre flip | 552 | 2 | 9/10 | 10/10 | 10/10 | 24.6 cm | 0.03 | not filmed |
| down_h ollie down 1 | 552 | 2 | 10/10 | 10/10 | 10/10 | 15.6 cm | 0.01 | not filmed |
| down_h ollie down 2 | 552 | 2 | 10/10 | 10/10 | 10/10 | 15.7 cm | 0.01 | not filmed |
| down_h ollie down 3 | 552 | 2 | 9/10 | 9/10 | 10/10 | 15.7 cm | 0.01 | not filmed |
| down_h tre flip down 1 | 552 | 2 | 10/10 | 10/10 | 10/10 | 25.0 cm | 0.02 | not filmed |
| down_h tre flip down 2 | 552 | 2 | 7/10 | 7/10 | 10/10 | 25.0 cm | 0.03 | not filmed |
| down_h tre flip down 3 | 552 | 2 | 9/10 | 9/10 | 10/10 | 24.9 cm | 0.02 | not filmed |
| down_i ollie | 505 | 2 | 10/10 | 10/10 | 10/10 | 14.6 cm | 0.01 | not filmed |
| down_i tre flip | 505 | 2 | 10/10 | 10/10 | 10/10 | 24.7 cm | 0.03 | not filmed |
| down_i ollie down 1 | 505 | 2 | 10/10 | 10/10 | 10/10 | 15.4 cm | 0.01 | not filmed |
| down_i ollie down 2 | 505 | 2 | 10/10 | 10/10 | 10/10 | 15.9 cm | 0.01 | not filmed |
| down_i ollie down 3 | 505 | 2 | 10/10 | 10/10 | 10/10 | 15.9 cm | 0.01 | not filmed |
| down_i tre flip down 1 | 505 | 2 | 8/10 | 9/10 | 10/10 | 24.9 cm | 0.02 | not filmed |
| down_i tre flip down 2 | 505 | 2 | 10/10 | 10/10 | 10/10 | 25.0 cm | 0.04 | not filmed |
| down_i tre flip down 3 | 505 | 2 | 5/10 | 5/10 | 10/10 | 25.2 cm | 0.03 | not filmed |
| down_h ollie | 888 | 2 | 10/10 | 10/10 | 10/10 | 14.9 cm | 0.01 | not filmed |
| down_h tre flip | 888 | 2 | 10/10 | 10/10 | 10/10 | 25.0 cm | 0.03 | not filmed |
| down_h ollie down 1 | 888 | 2 | 10/10 | 10/10 | 10/10 | 15.4 cm | 0.01 | not filmed |
| down_h ollie down 2 | 888 | 2 | 10/10 | 10/10 | 10/10 | 15.9 cm | 0.01 | not filmed |
| down_h ollie down 3 | 888 | 2 | 10/10 | 10/10 | 10/10 | 15.9 cm | 0.01 | not filmed |
| down_h tre flip down 1 | 888 | 2 | 9/10 | 10/10 | 10/10 | 25.1 cm | 0.02 | not filmed |
| down_h tre flip down 2 | 888 | 2 | 9/10 | 10/10 | 10/10 | 25.3 cm | 0.03 | not filmed |
| down_h tre flip down 3 | 888 | 2 | 6/10 | 6/10 | 10/10 | 25.4 cm | 0.04 | not filmed |
| down_i ollie | 818 | 2 | 10/10 | 10/10 | 10/10 | 14.7 cm | 0.01 | not filmed |
| down_i tre flip | 818 | 2 | 10/10 | 10/10 | 10/10 | 24.3 cm | 0.04 | not filmed |
| down_i ollie down 1 | 818 | 2 | 10/10 | 10/10 | 10/10 | 15.4 cm | 0.01 | not filmed |
| down_i ollie down 2 | 818 | 2 | 10/10 | 10/10 | 10/10 | 15.8 cm | 0.01 | not filmed |
| down_i ollie down 3 | 818 | 2 | 9/10 | 9/10 | 10/10 | 15.8 cm | 0.02 | not filmed |
| down_i tre flip down 1 | 818 | 2 | 9/10 | 10/10 | 10/10 | 24.7 cm | 0.02 | not filmed |
| down_i tre flip down 2 | 818 | 2 | 7/10 | 8/10 | 10/10 | 24.7 cm | 0.02 | not filmed |
| down_i tre flip down 3 | 818 | 2 | 6/10 | 6/10 | 10/10 | 24.6 cm | 0.06 | not filmed |
| down_h ollie | 1223 | 2 | 10/10 | 10/10 | 10/10 | 15.0 cm | 0.01 | not filmed |
| down_h tre flip | 1223 | 2 | 8/10 | 8/10 | 10/10 | 24.8 cm | 0.03 | not filmed |
| down_h ollie down 1 | 1223 | 2 | 10/10 | 10/10 | 10/10 | 15.6 cm | 0.01 | not filmed |
| down_h ollie down 2 | 1223 | 2 | 10/10 | 10/10 | 10/10 | 15.9 cm | 0.01 | not filmed |
| down_h ollie down 3 | 1223 | 2 | 10/10 | 10/10 | 10/10 | 15.7 cm | 0.01 | not filmed |
| down_h tre flip down 1 | 1223 | 2 | 10/10 | 10/10 | 10/10 | 25.1 cm | 0.02 | not filmed |
| down_h tre flip down 2 | 1223 | 2 | 7/10 | 8/10 | 10/10 | 25.2 cm | 0.03 | not filmed |
| down_i ollie | 1131 | 2 | 10/10 | 10/10 | 10/10 | 14.8 cm | 0.01 | not filmed |
| down_i tre flip | 1131 | 2 | 10/10 | 10/10 | 10/10 | 24.4 cm | 0.05 | not filmed |
| down_i ollie down 1 | 1131 | 2 | 10/10 | 10/10 | 10/10 | 15.5 cm | 0.01 | not filmed |
| down_i ollie down 2 | 1131 | 2 | 10/10 | 10/10 | 10/10 | 15.9 cm | 0.01 | not filmed |
| down_i ollie down 3 | 1131 | 2 | 10/10 | 10/10 | 10/10 | 15.9 cm | 0.01 | not filmed |
| down_i tre flip down 1 | 1131 | 2 | 10/10 | 10/10 | 10/10 | 24.8 cm | 0.03 | not filmed |
| down_i tre flip down 2 | 1131 | 2 | 5/10 | 6/10 | 10/10 | 24.7 cm | 0.03 | not filmed |
| down_i tre flip down 3 | 1131 | 2 | 7/10 | 7/10 | 10/10 | 24.5 cm | 0.05 | not filmed |
| down_h tre flip down 3 | 1223 | 2 | 7/10 | 7/10 | 10/10 | 24.9 cm | 0.03 | not filmed |
| down_h ollie | 1561 | 2 | 10/10 | 10/10 | 10/10 | 15.0 cm | 0.01 | not filmed |
| down_h tre flip | 1561 | 2 | 10/10 | 10/10 | 10/10 | 24.8 cm | 0.02 | not filmed |
| down_h ollie down 1 | 1561 | 2 | 10/10 | 10/10 | 10/10 | 15.7 cm | 0.01 | not filmed |
| down_h ollie down 2 | 1561 | 2 | 10/10 | 10/10 | 10/10 | 15.9 cm | 0.01 | not filmed |
| down_h ollie down 3 | 1561 | 2 | 10/10 | 10/10 | 10/10 | 15.9 cm | 0.01 | not filmed |
| down_h tre flip down 1 | 1561 | 2 | 10/10 | 10/10 | 10/10 | 25.0 cm | 0.02 | not filmed |
| down_h tre flip down 2 | 1561 | 2 | 7/10 | 9/10 | 10/10 | 25.1 cm | 0.02 | not filmed |
| down_h tre flip down 3 | 1561 | 2 | 10/10 | 10/10 | 10/10 | 25.0 cm | 0.02 | not filmed |
| down_h ollie | 1899 | 2 | 10/10 | 10/10 | 10/10 | 15.5 cm | 0.01 | not filmed |
| down_h tre flip | 1899 | 2 | 10/10 | 10/10 | 10/10 | 24.6 cm | 0.03 | not filmed |
| down_h ollie down 1 | 1899 | 2 | 10/10 | 10/10 | 10/10 | 15.9 cm | 0.01 | not filmed |
| down_h ollie down 2 | 1899 | 2 | 10/10 | 10/10 | 10/10 | 16.2 cm | 0.01 | not filmed |
| down_h ollie down 3 | 1899 | 2 | 10/10 | 10/10 | 10/10 | 16.1 cm | 0.01 | not filmed |
| down_h tre flip down 1 | 1899 | 2 | 10/10 | 10/10 | 10/10 | 25.1 cm | 0.02 | not filmed |
| down_h tre flip down 2 | 1899 | 2 | 8/10 | 9/10 | 10/10 | 24.9 cm | 0.03 | not filmed |
| down_h tre flip down 3 | 1899 | 2 | 8/10 | 8/10 | 10/10 | 25.0 cm | 0.03 | not filmed |
| down_j ollie | 182 | 2 | 10/10 | 10/10 | 10/10 | 14.6 cm | 0.01 | not filmed |
| down_j tre flip | 182 | 2 | 9/10 | 9/10 | 10/10 | 24.6 cm | 0.03 | not filmed |
| down_j ollie down 1 | 182 | 2 | 10/10 | 10/10 | 10/10 | 15.7 cm | 0.01 | not filmed |
| down_j ollie down 2 | 182 | 2 | 9/10 | 9/10 | 10/10 | 15.7 cm | 0.01 | not filmed |
| down_j ollie down 3 | 182 | 2 | 10/10 | 10/10 | 10/10 | 15.9 cm | 0.01 | not filmed |
| down_j tre flip down 1 | 182 | 2 | 8/10 | 10/10 | 10/10 | 24.8 cm | 0.02 | not filmed |
| down_j tre flip down 2 | 182 | 2 | 9/10 | 10/10 | 10/10 | 24.6 cm | 0.04 | not filmed |
| down_j tre flip down 3 | 182 | 2 | 7/10 | 8/10 | 10/10 | 24.0 cm | 0.03 | not filmed |
| down_h ollie | 2237 | 2 | 10/10 | 10/10 | 10/10 | 15.2 cm | 0.01 | not filmed |
| down_h tre flip | 2237 | 2 | 10/10 | 10/10 | 10/10 | 24.4 cm | 0.02 | not filmed |
| down_j ollie | 498 | 2 | 10/10 | 10/10 | 10/10 | 15.2 cm | 0.01 | not filmed |
| down_j tre flip | 498 | 2 | 10/10 | 10/10 | 10/10 | 24.6 cm | 0.03 | not filmed |
| down_j ollie down 1 | 498 | 2 | 10/10 | 10/10 | 10/10 | 15.7 cm | 0.01 | not filmed |
| down_j ollie down 2 | 498 | 2 | 10/10 | 10/10 | 10/10 | 15.9 cm | 0.01 | not filmed |
| down_j ollie down 3 | 498 | 2 | 8/10 | 9/10 | 10/10 | 16.0 cm | 0.01 | not filmed |
| down_h ollie down 1 | 2237 | 2 | 10/10 | 10/10 | 10/10 | 16.0 cm | 0.01 | not filmed |
| down_h ollie down 2 | 2237 | 2 | 10/10 | 10/10 | 10/10 | 16.2 cm | 0.01 | not filmed |
| down_h ollie down 3 | 2237 | 2 | 10/10 | 10/10 | 10/10 | 16.4 cm | 0.01 | not filmed |
| down_h tre flip down 1 | 2237 | 2 | 10/10 | 10/10 | 10/10 | 24.7 cm | 0.02 | not filmed |
| down_h tre flip down 2 | 2237 | 2 | 8/10 | 8/10 | 10/10 | 24.7 cm | 0.04 | not filmed |
| down_h tre flip down 3 | 2237 | 2 | 8/10 | 8/10 | 10/10 | 24.8 cm | 0.03 | not filmed |
| down_j tre flip down 1 | 498 | 2 | 8/10 | 9/10 | 10/10 | 24.5 cm | 0.02 | not filmed |
| down_j tre flip down 2 | 498 | 2 | 7/10 | 7/10 | 10/10 | 24.7 cm | 0.02 | not filmed |
| down_j tre flip down 3 | 498 | 2 | 6/10 | 7/10 | 10/10 | 24.5 cm | 0.03 | not filmed |
| down_j ollie | 818 | 2 | 10/10 | 10/10 | 10/10 | 15.0 cm | 0.01 | not filmed |
| down_j tre flip | 818 | 2 | 10/10 | 10/10 | 10/10 | 24.5 cm | 0.03 | not filmed |
| down_j ollie down 1 | 818 | 2 | 10/10 | 10/10 | 10/10 | 15.5 cm | 0.01 | not filmed |
| down_h ollie | 2573 | 2 | 10/10 | 10/10 | 10/10 | 15.4 cm | 0.01 | not filmed |
| down_h tre flip | 2573 | 2 | 9/10 | 9/10 | 10/10 | 24.6 cm | 0.04 | not filmed |
| down_h ollie down 1 | 2573 | 2 | 10/10 | 10/10 | 10/10 | 16.2 cm | 0.01 | not filmed |
| down_h ollie down 2 | 2573 | 2 | 10/10 | 10/10 | 10/10 | 16.4 cm | 0.01 | not filmed |
| down_h ollie down 3 | 2573 | 2 | 10/10 | 10/10 | 10/10 | 16.6 cm | 0.01 | not filmed |
| down_h tre flip down 1 | 2573 | 2 | 9/10 | 10/10 | 10/10 | 24.9 cm | 0.02 | not filmed |
| down_h tre flip down 2 | 2573 | 2 | 8/10 | 8/10 | 10/10 | 24.9 cm | 0.03 | not filmed |
| down_h tre flip down 3 | 2573 | 2 | 8/10 | 8/10 | 10/10 | 24.8 cm | 0.02 | not filmed |
| down_j ollie down 2 | 818 | 2 | 10/10 | 10/10 | 10/10 | 15.8 cm | 0.01 | not filmed |
| down_j ollie down 3 | 818 | 2 | 9/10 | 10/10 | 10/10 | 16.0 cm | 0.01 | not filmed |
| down_j tre flip down 1 | 818 | 2 | 9/10 | 10/10 | 10/10 | 24.7 cm | 0.02 | not filmed |
| down_j tre flip down 2 | 818 | 2 | 8/10 | 10/10 | 10/10 | 25.0 cm | 0.03 | not filmed |
| down_j tre flip down 3 | 818 | 2 | 5/10 | 7/10 | 10/10 | 24.9 cm | 0.03 | not filmed |
| down_h ollie | 2912 | 2 | 10/10 | 10/10 | 10/10 | 15.1 cm | 0.01 | not filmed |
| down_h tre flip | 2912 | 2 | 10/10 | 10/10 | 10/10 | 24.2 cm | 0.03 | not filmed |
| down_h ollie down 1 | 2912 | 2 | 10/10 | 10/10 | 10/10 | 16.0 cm | 0.01 | not filmed |
| down_h ollie down 2 | 2912 | 2 | 10/10 | 10/10 | 10/10 | 16.4 cm | 0.01 | not filmed |
| down_h ollie down 3 | 2912 | 2 | 10/10 | 10/10 | 10/10 | 16.5 cm | 0.01 | not filmed |
| down_h tre flip down 1 | 2912 | 2 | 10/10 | 10/10 | 10/10 | 24.9 cm | 0.02 | not filmed |
| down_h tre flip down 2 | 2912 | 2 | 8/10 | 8/10 | 10/10 | 24.9 cm | 0.02 | not filmed |
| down_h tre flip down 3 | 2912 | 2 | 7/10 | 7/10 | 10/10 | 24.5 cm | 0.02 | not filmed |
| down_h ollie | 3250 | 2 | 10/10 | 10/10 | 10/10 | 15.0 cm | 0.01 | not filmed |
| down_h tre flip | 3250 | 2 | 10/10 | 10/10 | 10/10 | 24.6 cm | 0.03 | not filmed |
| down_h ollie down 1 | 3250 | 2 | 10/10 | 10/10 | 10/10 | 16.0 cm | 0.01 | not filmed |
| down_h ollie down 2 | 3250 | 2 | 10/10 | 10/10 | 10/10 | 16.1 cm | 0.01 | not filmed |
| down_h ollie down 3 | 3250 | 2 | 10/10 | 10/10 | 10/10 | 16.3 cm | 0.01 | not filmed |
| down_h tre flip down 1 | 3250 | 2 | 10/10 | 10/10 | 10/10 | 24.8 cm | 0.02 | not filmed |
| down_h tre flip down 2 | 3250 | 2 | 10/10 | 10/10 | 10/10 | 24.8 cm | 0.03 | not filmed |
| down_h tre flip down 3 | 3250 | 2 | 9/10 | 10/10 | 10/10 | 24.6 cm | 0.02 | not filmed |
| down_k ollie | 153 | 2 | 20/20 | 20/20 | 20/20 | 14.9 cm | 0.01 | not filmed |
| down_k tre flip | 153 | 2 | 20/20 | 20/20 | 20/20 | 23.7 cm | 0.04 | not filmed |
| down_k ollie down 1 | 153 | 2 | 20/20 | 20/20 | 20/20 | 15.8 cm | 0.01 | not filmed |
| down_k ollie down 2 | 153 | 2 | 19/20 | 19/20 | 20/20 | 16.2 cm | 0.02 | not filmed |
| down_k ollie down 3 | 153 | 2 | 20/20 | 20/20 | 20/20 | 16.3 cm | 0.02 | not filmed |
| down_k tre flip down 1 | 153 | 2 | 19/20 | 20/20 | 20/20 | 24.0 cm | 0.02 | not filmed |
| down_k tre flip down 2 | 153 | 2 | 19/20 | 20/20 | 20/20 | 24.0 cm | 0.03 | not filmed |
| down_k tre flip down 3 | 153 | 2 | 18/20 | 19/20 | 20/20 | 24.1 cm | 0.02 | not filmed |
| down_h ollie | 3586 | 2 | 10/10 | 10/10 | 10/10 | 15.0 cm | 0.01 | not filmed |
| down_h tre flip | 3586 | 2 | 9/10 | 9/10 | 10/10 | 24.2 cm | 0.03 | not filmed |
| down_h ollie down 1 | 3586 | 2 | 10/10 | 10/10 | 10/10 | 16.1 cm | 0.01 | not filmed |
| down_h ollie down 2 | 3586 | 2 | 10/10 | 10/10 | 10/10 | 16.5 cm | 0.01 | not filmed |
| down_h ollie down 3 | 3586 | 2 | 10/10 | 10/10 | 10/10 | 16.4 cm | 0.01 | not filmed |
| down_h tre flip down 1 | 3586 | 2 | 10/10 | 10/10 | 10/10 | 24.7 cm | 0.02 | not filmed |
| down_h tre flip down 2 | 3586 | 2 | 10/10 | 10/10 | 10/10 | 24.9 cm | 0.02 | not filmed |
| down_h tre flip down 3 | 3586 | 2 | 7/10 | 8/10 | 10/10 | 24.6 cm | 0.03 | not filmed |
| down_k ollie | 404 | 2 | 20/20 | 20/20 | 20/20 | 15.1 cm | 0.01 | not filmed |
| down_k tre flip | 404 | 2 | 20/20 | 20/20 | 20/20 | 24.3 cm | 0.03 | not filmed |
| down_k ollie down 1 | 404 | 2 | 20/20 | 20/20 | 20/20 | 15.7 cm | 0.01 | not filmed |
| down_k ollie down 2 | 404 | 2 | 20/20 | 20/20 | 20/20 | 16.0 cm | 0.01 | not filmed |
| down_k ollie down 3 | 404 | 2 | 19/20 | 19/20 | 20/20 | 16.1 cm | 0.01 | not filmed |
| down_k tre flip down 1 | 404 | 2 | 18/20 | 19/20 | 20/20 | 24.8 cm | 0.03 | not filmed |
| down_k tre flip down 2 | 404 | 2 | 19/20 | 20/20 | 20/20 | 24.7 cm | 0.03 | not filmed |
| down_k tre flip down 3 | 404 | 2 | 15/20 | 16/20 | 20/20 | 24.6 cm | 0.04 | not filmed |
| down_h ollie | 3924 | 2 | 10/10 | 10/10 | 10/10 | 15.1 cm | 0.01 | not filmed |
| down_h tre flip | 3924 | 2 | 10/10 | 10/10 | 10/10 | 24.3 cm | 0.02 | not filmed |
| down_h ollie down 1 | 3924 | 2 | 10/10 | 10/10 | 10/10 | 16.1 cm | 0.01 | not filmed |
| down_h ollie down 2 | 3924 | 2 | 10/10 | 10/10 | 10/10 | 16.4 cm | 0.01 | not filmed |
| down_h ollie down 3 | 3924 | 2 | 10/10 | 10/10 | 10/10 | 16.6 cm | 0.02 | not filmed |
| down_h tre flip down 1 | 3924 | 2 | 10/10 | 10/10 | 10/10 | 24.5 cm | 0.03 | not filmed |
| down_h tre flip down 2 | 3924 | 2 | 8/10 | 9/10 | 10/10 | 24.5 cm | 0.03 | not filmed |
| down_h tre flip down 3 | 3924 | 2 | 7/10 | 9/10 | 10/10 | 24.6 cm | 0.03 | not filmed |
| down_k ollie | 655 | 2 | 20/20 | 20/20 | 20/20 | 15.3 cm | 0.01 | not filmed |
| down_k tre flip | 655 | 2 | 20/20 | 20/20 | 20/20 | 24.2 cm | 0.03 | not filmed |
| down_k ollie down 1 | 655 | 2 | 20/20 | 20/20 | 20/20 | 16.1 cm | 0.01 | not filmed |
| down_k ollie down 2 | 655 | 2 | 20/20 | 20/20 | 20/20 | 16.4 cm | 0.01 | not filmed |
| down_k ollie down 3 | 655 | 2 | 19/20 | 19/20 | 20/20 | 16.5 cm | 0.01 | not filmed |
| down_k tre flip down 1 | 655 | 2 | 20/20 | 20/20 | 20/20 | 24.7 cm | 0.04 | not filmed |
| down_k tre flip down 2 | 655 | 2 | 18/20 | 19/20 | 20/20 | 24.6 cm | 0.04 | not filmed |
| down_k tre flip down 3 | 655 | 2 | 15/20 | 15/20 | 20/20 | 24.4 cm | 0.05 | not filmed |
| down_h ollie | 4261 | 2 | 10/10 | 10/10 | 10/10 | 15.2 cm | 0.01 | not filmed |
| down_h tre flip | 4261 | 2 | 10/10 | 10/10 | 10/10 | 24.4 cm | 0.02 | not filmed |
| down_h ollie down 1 | 4261 | 2 | 10/10 | 10/10 | 10/10 | 16.3 cm | 0.01 | not filmed |
| down_h ollie down 2 | 4261 | 2 | 10/10 | 10/10 | 10/10 | 16.4 cm | 0.01 | not filmed |
| down_h ollie down 3 | 4261 | 2 | 10/10 | 10/10 | 10/10 | 16.5 cm | 0.02 | not filmed |
| down_h tre flip down 1 | 4261 | 2 | 9/10 | 10/10 | 10/10 | 24.7 cm | 0.04 | not filmed |
| down_h tre flip down 2 | 4261 | 2 | 9/10 | 9/10 | 10/10 | 24.7 cm | 0.02 | not filmed |
| down_h tre flip down 3 | 4261 | 2 | 10/10 | 10/10 | 10/10 | 24.8 cm | 0.04 | not filmed |
| down_k ollie | 905 | 2 | 20/20 | 20/20 | 20/20 | 15.3 cm | 0.01 | not filmed |
| down_k tre flip | 905 | 2 | 20/20 | 20/20 | 20/20 | 24.2 cm | 0.03 | not filmed |
| down_k ollie down 1 | 905 | 2 | 20/20 | 20/20 | 20/20 | 16.1 cm | 0.01 | not filmed |
| down_k ollie down 2 | 905 | 2 | 20/20 | 20/20 | 20/20 | 16.5 cm | 0.01 | not filmed |
| down_k ollie down 3 | 905 | 2 | 19/20 | 19/20 | 20/20 | 16.6 cm | 0.01 | not filmed |
| down_k tre flip down 1 | 905 | 2 | 19/20 | 20/20 | 20/20 | 24.5 cm | 0.04 | not filmed |
| down_k tre flip down 2 | 905 | 2 | 16/20 | 18/20 | 20/20 | 24.6 cm | 0.05 | not filmed |
| down_k tre flip down 3 | 905 | 2 | 15/20 | 17/20 | 20/20 | 24.4 cm | 0.04 | not filmed |
| down_h ollie | 4597 | 2 | 10/10 | 10/10 | 10/10 | 15.3 cm | 0.01 | not filmed |
| down_h tre flip | 4597 | 2 | 10/10 | 10/10 | 10/10 | 24.6 cm | 0.03 | not filmed |
| down_h ollie down 1 | 4597 | 2 | 10/10 | 10/10 | 10/10 | 15.9 cm | 0.01 | not filmed |
| down_h ollie down 2 | 4597 | 2 | 10/10 | 10/10 | 10/10 | 16.4 cm | 0.01 | not filmed |
| down_h ollie down 3 | 4597 | 2 | 10/10 | 10/10 | 10/10 | 16.4 cm | 0.02 | not filmed |
| down_h tre flip down 1 | 4597 | 2 | 10/10 | 10/10 | 10/10 | 24.6 cm | 0.02 | not filmed |
| down_h tre flip down 2 | 4597 | 2 | 10/10 | 10/10 | 10/10 | 24.7 cm | 0.02 | not filmed |
| down_h tre flip down 3 | 4597 | 2 | 9/10 | 9/10 | 10/10 | 24.6 cm | 0.04 | not filmed |
| down_k ollie | 1156 | 2 | 20/20 | 20/20 | 20/20 | 15.6 cm | 0.01 | not filmed |
| down_k tre flip | 1156 | 2 | 20/20 | 20/20 | 20/20 | 24.1 cm | 0.03 | not filmed |
| down_k ollie down 1 | 1156 | 2 | 20/20 | 20/20 | 20/20 | 16.2 cm | 0.01 | not filmed |
| down_k ollie down 2 | 1156 | 2 | 20/20 | 20/20 | 20/20 | 16.5 cm | 0.01 | not filmed |
| down_k ollie down 3 | 1156 | 2 | 19/20 | 19/20 | 20/20 | 16.6 cm | 0.02 | not filmed |
| down_k tre flip down 1 | 1156 | 2 | 18/20 | 20/20 | 20/20 | 24.4 cm | 0.03 | not filmed |
| down_k tre flip down 2 | 1156 | 2 | 16/20 | 19/20 | 20/20 | 24.4 cm | 0.03 | not filmed |
| down_k tre flip down 3 | 1156 | 2 | 14/20 | 15/20 | 20/20 | 24.3 cm | 0.05 | not filmed |
| down_h ollie | 4935 | 2 | 10/10 | 10/10 | 10/10 | 15.5 cm | 0.01 | not filmed |
| down_h tre flip | 4935 | 2 | 9/10 | 9/10 | 10/10 | 24.4 cm | 0.03 | not filmed |
| down_h ollie down 1 | 4935 | 2 | 10/10 | 10/10 | 10/10 | 16.1 cm | 0.01 | not filmed |
| down_h ollie down 2 | 4935 | 2 | 10/10 | 10/10 | 10/10 | 16.5 cm | 0.01 | not filmed |
| down_h ollie down 3 | 4935 | 2 | 10/10 | 10/10 | 10/10 | 16.5 cm | 0.02 | not filmed |
| down_h tre flip down 1 | 4935 | 2 | 9/10 | 10/10 | 10/10 | 24.6 cm | 0.04 | not filmed |
| down_h tre flip down 2 | 4935 | 2 | 10/10 | 10/10 | 10/10 | 24.7 cm | 0.03 | not filmed |
| down_h tre flip down 3 | 4935 | 2 | 9/10 | 9/10 | 10/10 | 24.4 cm | 0.03 | not filmed |
| down_k ollie | 1407 | 2 | 20/20 | 20/20 | 20/20 | 15.4 cm | 0.01 | not filmed |
| down_k tre flip | 1407 | 2 | 20/20 | 20/20 | 20/20 | 24.2 cm | 0.03 | not filmed |
| down_k ollie down 1 | 1407 | 2 | 20/20 | 20/20 | 20/20 | 16.1 cm | 0.02 | not filmed |
| down_k ollie down 2 | 1407 | 2 | 20/20 | 20/20 | 20/20 | 16.5 cm | 0.01 | not filmed |
| down_k ollie down 3 | 1407 | 2 | 19/20 | 19/20 | 20/20 | 16.6 cm | 0.01 | not filmed |
| down_k tre flip down 1 | 1407 | 2 | 18/20 | 20/20 | 20/20 | 24.5 cm | 0.03 | not filmed |
| down_k tre flip down 2 | 1407 | 2 | 15/20 | 20/20 | 20/20 | 24.5 cm | 0.04 | not filmed |
| down_k tre flip down 3 | 1407 | 2 | 13/20 | 16/20 | 20/20 | 24.4 cm | 0.04 | not filmed |
| down_k ollie | 1660 | 2 | 20/20 | 20/20 | 20/20 | 15.8 cm | 0.01 | not filmed |
| down_k tre flip | 1660 | 2 | 20/20 | 20/20 | 20/20 | 24.2 cm | 0.02 | not filmed |
| down_k ollie down 1 | 1660 | 2 | 20/20 | 20/20 | 20/20 | 16.1 cm | 0.01 | not filmed |
| down_k ollie down 2 | 1660 | 2 | 20/20 | 20/20 | 20/20 | 16.3 cm | 0.01 | not filmed |
| down_k ollie down 3 | 1660 | 2 | 20/20 | 20/20 | 20/20 | 16.5 cm | 0.01 | not filmed |
| down_k tre flip down 1 | 1660 | 2 | 19/20 | 20/20 | 20/20 | 24.4 cm | 0.03 | not filmed |
| down_k tre flip down 2 | 1660 | 2 | 18/20 | 20/20 | 20/20 | 24.4 cm | 0.03 | not filmed |
| down_k tre flip down 3 | 1660 | 2 | 12/20 | 14/20 | 20/20 | 23.9 cm | 0.04 | not filmed |
| down_k ollie | 1913 | 2 | 20/20 | 20/20 | 20/20 | 15.8 cm | 0.01 | not filmed |
| down_k tre flip | 1913 | 2 | 20/20 | 20/20 | 20/20 | 24.3 cm | 0.03 | not filmed |
| down_k ollie down 1 | 1913 | 2 | 20/20 | 20/20 | 20/20 | 16.0 cm | 0.02 | not filmed |
| down_k ollie down 2 | 1913 | 2 | 20/20 | 20/20 | 20/20 | 16.4 cm | 0.01 | not filmed |
| down_l ollie | 178 | 2 | 20/20 | 20/20 | 20/20 | 15.4 cm | 0.01 | not filmed |
| down_l tre flip | 178 | 2 | 20/20 | 20/20 | 20/20 | 24.3 cm | 0.04 | not filmed |
| down_l ollie down 1 | 178 | 2 | 20/20 | 20/20 | 20/20 | 15.9 cm | 0.01 | not filmed |
| down_l ollie down 2 | 178 | 2 | 19/20 | 19/20 | 20/20 | 16.2 cm | 0.01 | not filmed |
| down_l ollie down 3 | 178 | 2 | 20/20 | 20/20 | 20/20 | 16.4 cm | 0.01 | not filmed |
| down_k ollie down 3 | 1913 | 2 | 19/20 | 19/20 | 20/20 | 16.5 cm | 0.01 | not filmed |
| down_k tre flip down 1 | 1913 | 2 | 17/20 | 19/20 | 20/20 | 24.6 cm | 0.03 | not filmed |
| down_k tre flip down 2 | 1913 | 2 | 18/20 | 20/20 | 20/20 | 24.7 cm | 0.03 | not filmed |
| down_k tre flip down 3 | 1913 | 2 | 14/20 | 16/20 | 20/20 | 24.5 cm | 0.06 | not filmed |
| down_l tre flip down 1 | 178 | 2 | 19/20 | 20/20 | 20/20 | 24.4 cm | 0.03 | not filmed |
| down_l tre flip down 2 | 178 | 2 | 16/20 | 19/20 | 20/20 | 24.3 cm | 0.03 | not filmed |
| down_l tre flip down 3 | 178 | 2 | 13/20 | 16/20 | 20/20 | 24.3 cm | 0.03 | not filmed |
| down_k ollie | 2167 | 2 | 20/20 | 20/20 | 20/20 | 15.8 cm | 0.01 | not filmed |
| down_k tre flip | 2167 | 2 | 19/20 | 19/20 | 20/20 | 24.0 cm | 0.03 | not filmed |
| down_k ollie down 1 | 2167 | 2 | 20/20 | 20/20 | 20/20 | 16.1 cm | 0.01 | not filmed |
| down_k ollie down 2 | 2167 | 2 | 20/20 | 20/20 | 20/20 | 16.3 cm | 0.01 | not filmed |
| down_l ollie | 446 | 2 | 20/20 | 20/20 | 20/20 | 15.4 cm | 0.01 | not filmed |
| down_l tre flip | 446 | 2 | 20/20 | 20/20 | 20/20 | 24.6 cm | 0.03 | not filmed |
| down_l ollie down 1 | 446 | 2 | 20/20 | 20/20 | 20/20 | 15.8 cm | 0.01 | not filmed |
| down_l ollie down 2 | 446 | 2 | 20/20 | 20/20 | 20/20 | 16.2 cm | 0.01 | not filmed |
| down_l ollie down 3 | 446 | 2 | 20/20 | 20/20 | 20/20 | 16.6 cm | 0.01 | not filmed |
| down_k ollie down 3 | 2167 | 2 | 20/20 | 20/20 | 20/20 | 16.5 cm | 0.01 | not filmed |
| down_k tre flip down 1 | 2167 | 2 | 20/20 | 20/20 | 20/20 | 24.7 cm | 0.03 | not filmed |
| down_k tre flip down 2 | 2167 | 2 | 18/20 | 20/20 | 20/20 | 24.5 cm | 0.03 | not filmed |
| down_k tre flip down 3 | 2167 | 2 | 14/20 | 14/20 | 20/20 | 24.4 cm | 0.05 | not filmed |
| down_l tre flip down 1 | 446 | 2 | 20/20 | 20/20 | 20/20 | 25.0 cm | 0.02 | not filmed |
| down_l tre flip down 2 | 446 | 2 | 14/20 | 18/20 | 20/20 | 25.0 cm | 0.04 | not filmed |
| down_l tre flip down 3 | 446 | 2 | 14/20 | 15/20 | 20/20 | 25.0 cm | 0.03 | not filmed |
| down_k ollie | 2425 | 2 | 20/20 | 20/20 | 20/20 | 16.0 cm | 0.01 | not filmed |
| down_k tre flip | 2425 | 2 | 20/20 | 20/20 | 20/20 | 24.1 cm | 0.03 | not filmed |
| down_k ollie down 1 | 2425 | 2 | 20/20 | 20/20 | 20/20 | 16.1 cm | 0.01 | not filmed |
| down_l ollie | 711 | 2 | 20/20 | 20/20 | 20/20 | 15.0 cm | 0.01 | not filmed |
| down_l tre flip | 711 | 2 | 20/20 | 20/20 | 20/20 | 24.4 cm | 0.03 | not filmed |
| down_l ollie down 1 | 711 | 2 | 20/20 | 20/20 | 20/20 | 15.8 cm | 0.02 | not filmed |
| down_l ollie down 2 | 711 | 2 | 20/20 | 20/20 | 20/20 | 16.2 cm | 0.02 | not filmed |
| down_l ollie down 3 | 711 | 2 | 19/20 | 19/20 | 20/20 | 16.3 cm | 0.01 | not filmed |
| down_k ollie down 2 | 2425 | 2 | 20/20 | 20/20 | 20/20 | 16.5 cm | 0.01 | not filmed |
| down_k ollie down 3 | 2425 | 2 | 20/20 | 20/20 | 20/20 | 16.6 cm | 0.02 | not filmed |
| down_k tre flip down 1 | 2425 | 2 | 20/20 | 20/20 | 20/20 | 24.6 cm | 0.03 | not filmed |
| down_k tre flip down 2 | 2425 | 2 | 18/20 | 20/20 | 20/20 | 24.4 cm | 0.03 | not filmed |
| down_k tre flip down 3 | 2425 | 2 | 16/20 | 16/20 | 20/20 | 24.5 cm | 0.04 | not filmed |
| down_l tre flip down 1 | 711 | 2 | 18/20 | 20/20 | 20/20 | 24.7 cm | 0.02 | not filmed |
| down_l tre flip down 2 | 711 | 2 | 16/20 | 19/20 | 20/20 | 24.7 cm | 0.04 | not filmed |
| down_l tre flip down 3 | 711 | 2 | 14/20 | 15/20 | 20/20 | 24.7 cm | 0.05 | not filmed |
| down_k ollie | 2680 | 2 | 20/20 | 20/20 | 20/20 | 16.2 cm | 0.01 | not filmed |
| down_k tre flip | 2680 | 2 | 19/20 | 19/20 | 20/20 | 24.0 cm | 0.03 | not filmed |
| down_k ollie down 1 | 2680 | 2 | 20/20 | 20/20 | 20/20 | 16.2 cm | 0.01 | not filmed |
| down_k ollie down 2 | 2680 | 2 | 20/20 | 20/20 | 20/20 | 16.5 cm | 0.01 | not filmed |
| down_k ollie down 3 | 2680 | 2 | 20/20 | 20/20 | 20/20 | 16.7 cm | 0.02 | not filmed |
| down_k tre flip down 1 | 2680 | 2 | 20/20 | 20/20 | 20/20 | 24.6 cm | 0.03 | not filmed |
| down_k tre flip down 2 | 2680 | 2 | 17/20 | 20/20 | 20/20 | 24.6 cm | 0.03 | not filmed |
| down_k tre flip down 3 | 2680 | 2 | 17/20 | 17/20 | 20/20 | 24.6 cm | 0.03 | not filmed |
| down_k ollie | 2936 | 2 | 20/20 | 20/20 | 20/20 | 16.1 cm | 0.01 | not filmed |
| down_k tre flip | 2936 | 2 | 20/20 | 20/20 | 20/20 | 24.1 cm | 0.04 | not filmed |
| down_k ollie down 1 | 2936 | 2 | 20/20 | 20/20 | 20/20 | 16.2 cm | 0.01 | not filmed |
| down_k ollie down 2 | 2936 | 2 | 20/20 | 20/20 | 20/20 | 16.5 cm | 0.02 | not filmed |
| down_m ollie | 187 | 2 | 20/20 | 20/20 | 20/20 | 14.8 cm | 0.01 | not filmed |
| down_m tre flip | 187 | 2 | 20/20 | 20/20 | 20/20 | 23.7 cm | 0.03 | not filmed |
| down_m ollie down 1 | 187 | 2 | 20/20 | 20/20 | 20/20 | 15.7 cm | 0.02 | not filmed |
| down_m ollie down 2 | 187 | 2 | 20/20 | 20/20 | 20/20 | 15.8 cm | 0.01 | not filmed |
| down_m ollie down 3 | 187 | 2 | 19/20 | 20/20 | 20/20 | 15.9 cm | 0.01 | not filmed |
| down_k ollie down 3 | 2936 | 2 | 20/20 | 20/20 | 20/20 | 16.6 cm | 0.02 | not filmed |
| down_k tre flip down 1 | 2936 | 2 | 20/20 | 20/20 | 20/20 | 24.7 cm | 0.03 | not filmed |
| down_k tre flip down 2 | 2936 | 2 | 18/20 | 20/20 | 20/20 | 24.6 cm | 0.03 | not filmed |
| down_k tre flip down 3 | 2936 | 2 | 16/20 | 18/20 | 20/20 | 24.5 cm | 0.04 | not filmed |
| down_m tre flip down 1 | 187 | 2 | 18/20 | 20/20 | 20/20 | 24.1 cm | 0.03 | not filmed |
| down_m tre flip down 2 | 187 | 2 | 19/20 | 20/20 | 20/20 | 24.2 cm | 0.03 | not filmed |
| down_m tre flip down 3 | 187 | 2 | 19/20 | 19/20 | 20/20 | 23.8 cm | 0.04 | not filmed |
| down_k ollie | 3194 | 2 | 20/20 | 20/20 | 20/20 | 15.9 cm | 0.01 | not filmed |
| down_k tre flip | 3194 | 2 | 20/20 | 20/20 | 20/20 | 24.1 cm | 0.03 | not filmed |
| down_k ollie down 1 | 3194 | 2 | 20/20 | 20/20 | 20/20 | 16.2 cm | 0.01 | not filmed |
| down_k ollie down 2 | 3194 | 2 | 20/20 | 20/20 | 20/20 | 16.5 cm | 0.02 | not filmed |
| down_m ollie | 453 | 2 | 20/20 | 20/20 | 20/20 | 15.1 cm | 0.01 | not filmed |
| down_m tre flip | 453 | 2 | 19/20 | 19/20 | 20/20 | 24.2 cm | 0.03 | not filmed |
| down_m ollie down 1 | 453 | 2 | 20/20 | 20/20 | 20/20 | 15.5 cm | 0.02 | not filmed |
| down_m ollie down 2 | 453 | 2 | 20/20 | 20/20 | 20/20 | 15.7 cm | 0.01 | not filmed |
| down_m ollie down 3 | 453 | 2 | 18/20 | 19/20 | 20/20 | 15.9 cm | 0.02 | not filmed |
| down_k ollie down 3 | 3194 | 2 | 20/20 | 20/20 | 20/20 | 16.6 cm | 0.02 | not filmed |
| down_k tre flip down 1 | 3194 | 2 | 20/20 | 20/20 | 20/20 | 24.6 cm | 0.03 | not filmed |
| down_k tre flip down 2 | 3194 | 2 | 19/20 | 19/20 | 20/20 | 24.6 cm | 0.03 | not filmed |
| down_k tre flip down 3 | 3194 | 2 | 19/20 | 19/20 | 20/20 | 24.5 cm | 0.03 | not filmed |
| down_m tre flip down 1 | 453 | 2 | 20/20 | 20/20 | 20/20 | 24.7 cm | 0.04 | not filmed |
| down_m tre flip down 2 | 453 | 2 | 18/20 | 20/20 | 20/20 | 24.7 cm | 0.03 | not filmed |
| down_m tre flip down 3 | 453 | 2 | 14/20 | 15/20 | 20/20 | 24.3 cm | 0.03 | not filmed |
| down_k ollie | 3451 | 2 | 20/20 | 20/20 | 20/20 | 15.9 cm | 0.01 | not filmed |
| down_k tre flip | 3451 | 2 | 20/20 | 20/20 | 20/20 | 24.2 cm | 0.03 | not filmed |
| down_k ollie down 1 | 3451 | 2 | 20/20 | 20/20 | 20/20 | 16.2 cm | 0.01 | not filmed |
| down_k ollie down 2 | 3451 | 2 | 20/20 | 20/20 | 20/20 | 16.5 cm | 0.01 | not filmed |
| down_m ollie | 718 | 2 | 20/20 | 20/20 | 20/20 | 15.0 cm | 0.01 | not filmed |
| down_m tre flip | 718 | 2 | 20/20 | 20/20 | 20/20 | 24.5 cm | 0.03 | not filmed |
| down_m ollie down 1 | 718 | 2 | 20/20 | 20/20 | 20/20 | 15.2 cm | 0.02 | not filmed |
| down_m ollie down 2 | 718 | 2 | 19/20 | 19/20 | 20/20 | 15.5 cm | 0.01 | not filmed |
| down_m ollie down 3 | 718 | 2 | 18/20 | 19/20 | 20/20 | 15.8 cm | 0.01 | not filmed |
| down_k ollie down 3 | 3451 | 2 | 18/20 | 18/20 | 20/20 | 16.5 cm | 0.01 | not filmed |
| down_k tre flip down 1 | 3451 | 2 | 20/20 | 20/20 | 20/20 | 24.6 cm | 0.03 | not filmed |
| down_k tre flip down 2 | 3451 | 2 | 20/20 | 20/20 | 20/20 | 24.6 cm | 0.03 | not filmed |
| down_k tre flip down 3 | 3451 | 2 | 20/20 | 20/20 | 20/20 | 24.7 cm | 0.03 | not filmed |
| down_m tre flip down 1 | 718 | 2 | 18/20 | 20/20 | 20/20 | 24.7 cm | 0.03 | not filmed |
| down_m tre flip down 2 | 718 | 2 | 17/20 | 20/20 | 20/20 | 24.9 cm | 0.03 | not filmed |
| down_m tre flip down 3 | 718 | 2 | 14/20 | 17/20 | 20/20 | 24.9 cm | 0.04 | not filmed |
| down_k ollie | 3710 | 2 | 20/20 | 20/20 | 20/20 | 16.0 cm | 0.01 | not filmed |
| down_k tre flip | 3710 | 2 | 20/20 | 20/20 | 20/20 | 24.1 cm | 0.03 | not filmed |
| down_k ollie down 1 | 3710 | 2 | 20/20 | 20/20 | 20/20 | 16.2 cm | 0.01 | not filmed |
| down_k ollie down 2 | 3710 | 2 | 20/20 | 20/20 | 20/20 | 16.6 cm | 0.01 | not filmed |
| down_m ollie | 984 | 2 | 20/20 | 20/20 | 20/20 | 15.4 cm | 0.01 | not filmed |
| down_m tre flip | 984 | 2 | 19/20 | 19/20 | 20/20 | 24.3 cm | 0.03 | not filmed |
| down_m ollie down 1 | 984 | 2 | 20/20 | 20/20 | 20/20 | 15.6 cm | 0.01 | not filmed |
| down_m ollie down 2 | 984 | 2 | 20/20 | 20/20 | 20/20 | 15.9 cm | 0.01 | not filmed |
| down_m ollie down 3 | 984 | 2 | 18/20 | 18/20 | 20/20 | 16.3 cm | 0.01 | not filmed |
| down_k ollie down 3 | 3710 | 2 | 19/20 | 19/20 | 20/20 | 16.6 cm | 0.02 | not filmed |
| down_k tre flip down 1 | 3710 | 2 | 20/20 | 20/20 | 20/20 | 24.5 cm | 0.03 | not filmed |
| down_k tre flip down 2 | 3710 | 2 | 20/20 | 20/20 | 20/20 | 24.7 cm | 0.02 | not filmed |
| down_k tre flip down 3 | 3710 | 2 | 18/20 | 18/20 | 20/20 | 24.6 cm | 0.03 | not filmed |
| down_m tre flip down 1 | 984 | 2 | 19/20 | 20/20 | 20/20 | 24.7 cm | 0.03 | not filmed |
| down_m tre flip down 2 | 984 | 2 | 13/20 | 19/20 | 20/20 | 24.9 cm | 0.04 | not filmed |
| down_m tre flip down 3 | 984 | 2 | 14/20 | 16/20 | 20/20 | 24.9 cm | 0.03 | not filmed |
| down_k ollie | 3969 | 2 | 20/20 | 20/20 | 20/20 | 16.3 cm | 0.01 | not filmed |
| down_k tre flip | 3969 | 2 | 20/20 | 20/20 | 20/20 | 24.2 cm | 0.04 | not filmed |
| down_k ollie down 1 | 3969 | 2 | 20/20 | 20/20 | 20/20 | 16.2 cm | 0.01 | not filmed |
| down_k ollie down 2 | 3969 | 2 | 20/20 | 20/20 | 20/20 | 16.5 cm | 0.01 | not filmed |
| down_m ollie | 1251 | 2 | 20/20 | 20/20 | 20/20 | 15.4 cm | 0.01 | not filmed |
| down_m tre flip | 1251 | 2 | 19/20 | 19/20 | 20/20 | 24.3 cm | 0.04 | not filmed |
| down_m ollie down 1 | 1251 | 2 | 20/20 | 20/20 | 20/20 | 15.4 cm | 0.02 | not filmed |
| down_m ollie down 2 | 1251 | 2 | 20/20 | 20/20 | 20/20 | 15.8 cm | 0.01 | not filmed |
| down_m ollie down 3 | 1251 | 2 | 17/20 | 19/20 | 20/20 | 16.3 cm | 0.01 | not filmed |
| down_k ollie down 3 | 3969 | 2 | 19/20 | 19/20 | 20/20 | 16.7 cm | 0.02 | not filmed |
| down_k tre flip down 1 | 3969 | 2 | 19/20 | 20/20 | 20/20 | 24.6 cm | 0.03 | not filmed |
| down_k tre flip down 2 | 3969 | 2 | 20/20 | 20/20 | 20/20 | 24.7 cm | 0.03 | not filmed |
| down_k tre flip down 3 | 3969 | 2 | 19/20 | 19/20 | 20/20 | 24.6 cm | 0.03 | not filmed |
| down_m tre flip down 1 | 1251 | 2 | 19/20 | 20/20 | 20/20 | 24.5 cm | 0.02 | not filmed |
| down_m tre flip down 2 | 1251 | 2 | 11/20 | 16/20 | 20/20 | 24.6 cm | 0.03 | not filmed |
| down_m tre flip down 3 | 1251 | 2 | 11/20 | 14/20 | 20/20 | 24.8 cm | 0.05 | not filmed |
| down_k ollie | 4227 | 2 | 20/20 | 20/20 | 20/20 | 16.0 cm | 0.01 | not filmed |
| down_k tre flip | 4227 | 2 | 19/20 | 19/20 | 20/20 | 23.9 cm | 0.03 | not filmed |
| down_k ollie down 1 | 4227 | 2 | 20/20 | 20/20 | 20/20 | 16.2 cm | 0.01 | not filmed |
| down_k ollie down 2 | 4227 | 2 | 20/20 | 20/20 | 20/20 | 16.4 cm | 0.01 | not filmed |
| down_k ollie down 3 | 4227 | 2 | 19/20 | 19/20 | 20/20 | 16.5 cm | 0.02 | not filmed |
| down_k tre flip down 1 | 4227 | 2 | 20/20 | 20/20 | 20/20 | 24.5 cm | 0.03 | not filmed |
| down_k tre flip down 2 | 4227 | 2 | 19/20 | 20/20 | 20/20 | 24.5 cm | 0.03 | not filmed |
| down_k tre flip down 3 | 4227 | 2 | 17/20 | 17/20 | 20/20 | 24.4 cm | 0.04 | not filmed |
| down_k ollie | 4490 | 2 | 20/20 | 20/20 | 20/20 | 15.9 cm | 0.01 | not filmed |
| down_k tre flip | 4490 | 2 | 19/20 | 19/20 | 20/20 | 24.2 cm | 0.04 | not filmed |
| down_k ollie down 1 | 4490 | 2 | 20/20 | 20/20 | 20/20 | 16.2 cm | 0.01 | not filmed |
| down_k ollie down 2 | 4490 | 2 | 20/20 | 20/20 | 20/20 | 16.4 cm | 0.01 | not filmed |
| down_k ollie down 3 | 4490 | 2 | 20/20 | 20/20 | 20/20 | 16.6 cm | 0.01 | not filmed |
| down_k tre flip down 1 | 4490 | 2 | 19/20 | 20/20 | 20/20 | 24.5 cm | 0.03 | not filmed |
| down_k tre flip down 2 | 4490 | 2 | 18/20 | 19/20 | 20/20 | 24.5 cm | 0.03 | not filmed |
| down_k tre flip down 3 | 4490 | 2 | 19/20 | 19/20 | 20/20 | 24.6 cm | 0.04 | not filmed |
| down_n ollie | 187 | 2 | 20/20 | 20/20 | 20/20 | 15.3 cm | 0.01 | not filmed |
| down_n tre flip | 187 | 2 | 20/20 | 20/20 | 20/20 | 23.7 cm | 0.03 | not filmed |
| down_n ollie down 1 | 187 | 2 | 20/20 | 20/20 | 20/20 | 15.2 cm | 0.01 | not filmed |
| down_n ollie down 2 | 187 | 2 | 20/20 | 20/20 | 20/20 | 15.8 cm | 0.01 | not filmed |
| down_n ollie down 3 | 187 | 2 | 19/20 | 19/20 | 20/20 | 16.1 cm | 0.01 | not filmed |
| down_n tre flip down 1 | 187 | 2 | 18/20 | 19/20 | 20/20 | 23.9 cm | 0.02 | not filmed |
| down_n tre flip down 2 | 187 | 2 | 18/20 | 19/20 | 20/20 | 24.1 cm | 0.02 | not filmed |
| down_n tre flip down 3 | 187 | 2 | 20/20 | 20/20 | 20/20 | 24.0 cm | 0.03 | not filmed |
| down_k ollie | 4750 | 2 | 20/20 | 20/20 | 20/20 | 16.0 cm | 0.01 | not filmed |
| down_k tre flip | 4750 | 2 | 19/20 | 19/20 | 20/20 | 24.0 cm | 0.03 | not filmed |
| down_k ollie down 1 | 4750 | 2 | 20/20 | 20/20 | 20/20 | 16.1 cm | 0.01 | not filmed |
| down_k ollie down 2 | 4750 | 2 | 20/20 | 20/20 | 20/20 | 16.5 cm | 0.01 | not filmed |
| down_k ollie down 3 | 4750 | 2 | 20/20 | 20/20 | 20/20 | 16.6 cm | 0.02 | not filmed |
| down_k tre flip down 1 | 4750 | 2 | 19/20 | 20/20 | 20/20 | 24.4 cm | 0.02 | not filmed |
| down_k tre flip down 2 | 4750 | 2 | 19/20 | 20/20 | 20/20 | 24.4 cm | 0.03 | not filmed |
| down_k tre flip down 3 | 4750 | 2 | 18/20 | 19/20 | 20/20 | 24.4 cm | 0.03 | not filmed |
| down_n ollie | 454 | 2 | 20/20 | 20/20 | 20/20 | 15.5 cm | 0.01 | not filmed |
| down_n tre flip | 454 | 2 | 20/20 | 20/20 | 20/20 | 23.7 cm | 0.03 | not filmed |
| down_n ollie down 1 | 454 | 2 | 20/20 | 20/20 | 20/20 | 15.5 cm | 0.02 | not filmed |
| down_n ollie down 2 | 454 | 2 | 20/20 | 20/20 | 20/20 | 16.0 cm | 0.01 | not filmed |
| down_n ollie down 3 | 454 | 2 | 20/20 | 20/20 | 20/20 | 16.3 cm | 0.01 | not filmed |
| down_n tre flip down 1 | 454 | 2 | 20/20 | 20/20 | 20/20 | 24.1 cm | 0.03 | not filmed |
| down_n tre flip down 2 | 454 | 2 | 19/20 | 19/20 | 20/20 | 24.1 cm | 0.04 | not filmed |
| down_n tre flip down 3 | 454 | 2 | 18/20 | 18/20 | 20/20 | 24.0 cm | 0.04 | not filmed |
| down_k ollie | 5009 | 2 | 20/20 | 20/20 | 20/20 | 15.8 cm | 0.01 | not filmed |
| down_k tre flip | 5009 | 2 | 20/20 | 20/20 | 20/20 | 23.9 cm | 0.03 | not filmed |
| down_k ollie down 1 | 5009 | 2 | 20/20 | 20/20 | 20/20 | 16.2 cm | 0.01 | not filmed |
| down_k ollie down 2 | 5009 | 2 | 20/20 | 20/20 | 20/20 | 16.4 cm | 0.01 | not filmed |
| down_k ollie down 3 | 5009 | 2 | 20/20 | 20/20 | 20/20 | 16.6 cm | 0.01 | not filmed |
| down_k tre flip down 1 | 5009 | 2 | 19/20 | 20/20 | 20/20 | 24.3 cm | 0.03 | not filmed |
| down_k tre flip down 2 | 5009 | 2 | 18/20 | 20/20 | 20/20 | 24.4 cm | 0.03 | not filmed |
| down_k tre flip down 3 | 5009 | 2 | 18/20 | 19/20 | 20/20 | 24.4 cm | 0.03 | not filmed |
| down_n ollie | 720 | 2 | 20/20 | 20/20 | 20/20 | 15.6 cm | 0.01 | not filmed |
| down_n tre flip | 720 | 2 | 20/20 | 20/20 | 20/20 | 23.5 cm | 0.03 | not filmed |
| down_n ollie down 1 | 720 | 2 | 20/20 | 20/20 | 20/20 | 15.5 cm | 0.02 | not filmed |
| down_n ollie down 2 | 720 | 2 | 20/20 | 20/20 | 20/20 | 15.9 cm | 0.01 | not filmed |
| down_n ollie down 3 | 720 | 2 | 19/20 | 19/20 | 20/20 | 16.1 cm | 0.01 | not filmed |
| down_n tre flip down 1 | 720 | 2 | 18/20 | 20/20 | 20/20 | 23.6 cm | 0.03 | not filmed |
| down_n tre flip down 2 | 720 | 2 | 17/20 | 20/20 | 20/20 | 24.0 cm | 0.04 | not filmed |
| down_n tre flip down 3 | 720 | 2 | 14/20 | 15/20 | 20/20 | 24.0 cm | 0.03 | not filmed |
| down_k ollie | 5279 | 2 | 20/20 | 20/20 | 20/20 | 15.6 cm | 0.01 | not filmed |
| down_k tre flip | 5279 | 2 | 20/20 | 20/20 | 20/20 | 23.9 cm | 0.03 | not filmed |
| down_k ollie down 1 | 5279 | 2 | 20/20 | 20/20 | 20/20 | 16.1 cm | 0.01 | not filmed |
| down_k ollie down 2 | 5279 | 2 | 20/20 | 20/20 | 20/20 | 16.4 cm | 0.02 | not filmed |
| down_k ollie down 3 | 5279 | 2 | 19/20 | 19/20 | 20/20 | 16.4 cm | 0.02 | not filmed |
| down_k tre flip down 1 | 5279 | 2 | 18/20 | 20/20 | 20/20 | 24.3 cm | 0.03 | not filmed |
| down_k tre flip down 2 | 5279 | 2 | 18/20 | 20/20 | 20/20 | 24.5 cm | 0.03 | not filmed |
| down_k tre flip down 3 | 5279 | 2 | 19/20 | 20/20 | 20/20 | 24.3 cm | 0.04 | not filmed |
| down_n ollie | 985 | 2 | 20/20 | 20/20 | 20/20 | 15.8 cm | 0.01 | not filmed |
| down_n tre flip | 985 | 2 | 19/20 | 19/20 | 20/20 | 23.6 cm | 0.03 | not filmed |
| down_n ollie down 1 | 985 | 2 | 20/20 | 20/20 | 20/20 | 15.6 cm | 0.01 | not filmed |
| down_n ollie down 2 | 985 | 2 | 20/20 | 20/20 | 20/20 | 16.2 cm | 0.01 | not filmed |
| down_n ollie down 3 | 985 | 2 | 20/20 | 20/20 | 20/20 | 16.4 cm | 0.01 | not filmed |
| down_n tre flip down 1 | 985 | 2 | 19/20 | 20/20 | 20/20 | 24.1 cm | 0.03 | not filmed |
| down_n tre flip down 2 | 985 | 2 | 18/20 | 20/20 | 20/20 | 24.2 cm | 0.03 | not filmed |
| down_n tre flip down 3 | 985 | 2 | 16/20 | 16/20 | 20/20 | 23.8 cm | 0.03 | not filmed |
| down_k ollie | 5549 | 2 | 20/20 | 20/20 | 20/20 | 15.6 cm | 0.01 | not filmed |
| down_k tre flip | 5549 | 2 | 20/20 | 20/20 | 20/20 | 23.8 cm | 0.04 | not filmed |
| down_k ollie down 1 | 5549 | 2 | 20/20 | 20/20 | 20/20 | 16.0 cm | 0.01 | not filmed |
| down_k ollie down 2 | 5549 | 2 | 20/20 | 20/20 | 20/20 | 16.2 cm | 0.02 | not filmed |
| down_n ollie | 1253 | 2 | 20/20 | 20/20 | 20/20 | 15.7 cm | 0.01 | not filmed |
| down_n tre flip | 1253 | 2 | 20/20 | 20/20 | 20/20 | 23.8 cm | 0.03 | not filmed |
| down_k ollie down 3 | 5549 | 2 | 19/20 | 19/20 | 20/20 | 16.3 cm | 0.02 | not filmed |
| down_k tre flip down 1 | 5549 | 2 | 18/20 | 20/20 | 20/20 | 24.2 cm | 0.02 | not filmed |
| down_k tre flip down 2 | 5549 | 2 | 18/20 | 19/20 | 20/20 | 24.3 cm | 0.03 | not filmed |
| down_k tre flip down 3 | 5549 | 2 | 14/20 | 19/20 | 20/20 | 24.3 cm | 0.04 | not filmed |
| down_k ollie | 5681 | 2 | 20/20 | 20/20 | 20/20 | 15.3 cm | 0.01 | not filmed |
| down_k tre flip | 5681 | 2 | 20/20 | 20/20 | 20/20 | 23.9 cm | 0.03 | not filmed |
| down_k ollie down 1 | 5681 | 2 | 20/20 | 20/20 | 20/20 | 16.0 cm | 0.01 | not filmed |
| down_k ollie down 2 | 5681 | 2 | 20/20 | 20/20 | 20/20 | 16.2 cm | 0.01 | not filmed |
| down_k ollie down 3 | 5681 | 2 | 19/20 | 19/20 | 20/20 | 16.3 cm | 0.01 | not filmed |
| down_n ollie down 1 | 1253 | 2 | 20/20 | 20/20 | 20/20 | 15.8 cm | 0.01 | not filmed |
| down_n ollie down 2 | 1253 | 2 | 19/20 | 19/20 | 20/20 | 16.2 cm | 0.01 | not filmed |
| down_n ollie down 3 | 1253 | 2 | 20/20 | 20/20 | 20/20 | 16.3 cm | 0.01 | not filmed |
| down_n tre flip down 1 | 1253 | 2 | 17/20 | 20/20 | 20/20 | 24.1 cm | 0.03 | not filmed |
| down_n tre flip down 2 | 1253 | 2 | 17/20 | 19/20 | 20/20 | 24.3 cm | 0.03 | not filmed |
| down_n tre flip down 3 | 1253 | 2 | 17/20 | 17/20 | 20/20 | 24.1 cm | 0.03 | not filmed |
| down_k tre flip down 1 | 5681 | 2 | 18/20 | 20/20 | 20/20 | 24.3 cm | 0.02 | not filmed |
| down_k tre flip down 2 | 5681 | 2 | 18/20 | 20/20 | 20/20 | 24.4 cm | 0.03 | not filmed |
| down_k tre flip down 3 | 5681 | 2 | 18/20 | 20/20 | 20/20 | 24.2 cm | 0.03 | not filmed |
| down_n ollie | 1522 | 2 | 20/20 | 20/20 | 20/20 | 15.5 cm | 0.01 | not filmed |
| down_n tre flip | 1522 | 2 | 20/20 | 20/20 | 20/20 | 23.7 cm | 0.04 | not filmed |
| down_n ollie down 1 | 1522 | 2 | 20/20 | 20/20 | 20/20 | 15.6 cm | 0.01 | not filmed |
| down_n ollie down 2 | 1522 | 2 | 20/20 | 20/20 | 20/20 | 16.0 cm | 0.01 | not filmed |
| down_n ollie down 3 | 1522 | 2 | 18/20 | 18/20 | 20/20 | 16.3 cm | 0.01 | not filmed |
| down_n tre flip down 1 | 1522 | 2 | 20/20 | 20/20 | 20/20 | 24.0 cm | 0.03 | not filmed |
| down_n tre flip down 2 | 1522 | 2 | 18/20 | 19/20 | 20/20 | 24.2 cm | 0.03 | not filmed |
| down_n tre flip down 3 | 1522 | 2 | 19/20 | 19/20 | 20/20 | 23.8 cm | 0.03 | not filmed |
