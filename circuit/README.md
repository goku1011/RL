Reinforcement learning PPO for simple road scenarios with straights, curves

Code -
- /simulator/car.py - vehicle physics, bicycle model
- /simulator/environment.py - Gymnasium environment, modeling rewards, observation states
- /simulator/track.py - defining waypoints, road boundaries
- config.py - config parameters
- ppo.py - functions to calculate ppo loss, gae advantage and episode rollouts
- network.py - architecture for actor and critic, MLP


Running scripts -
1) train.py - main training loop
2) training_visualize.py - alternate main training loop with visualization
3) test_drive_visualize.py - load the model parameters, and execute to see the autonomous agent drive itself on simple road scenarios with straights, curves
4) manual.py - developed with pygame to drive manually using keypad keys



How to run - 
Run train.py with required config changes; then run test_drive_visualize.py to see the trained MLP driving the agent


Lessons during training - 
- set ACCELERATE > BRAKE, the network initially learns with random values; so if braking is larger, the agent does not move; the agent has to move around to learn;
- improvements in reward function, penalize when the agent accelerates & brakes at the same time;
