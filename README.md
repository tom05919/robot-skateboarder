# Robot Skateboarder

Train a simulated Unitree G1 to ollie and tre flip on a freely moving skateboard in MuJoCo. The goal is a skater you can cue while rolling, watch react to a bad setup, and see ride away. The owner skateboards and wants to learn the robotics behind every part of the demo.

**Start with the [implementation plan](IMPLEMENTATION_PLAN.md).** Its [session handoff](IMPLEMENTATION_PLAN.md#session-handoff) records what works, what remains untested, and the next task. See [AGENTS.md](AGENTS.md) for how to work in this repository.

| Core outcome | What you'll see |
| --- | --- |
| Ollie | A real tail pop, a level board in flight, a two-foot landing, and a stable ride away |
| Tre flip | One backside 360° board spin and one kickflip during the same jump, caught and ridden away |
| Interactive demo | Trigger either trick while rolling, perturb the setup, reset, and replay in slow motion |

The plan is to extract rider motion automatically from expert footage, track the deck separately, and adapt the motion to the G1. Test the first ollie reference in a small BlinkMimic pilot. PPO is the fallback if the learned dynamics struggle with the board. Personal video uploads and coaching are reach goals.

This repository starts with planning documents. Setup and run commands will be added here as each piece is implemented and tested.
