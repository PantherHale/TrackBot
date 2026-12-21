# test_brain_cartpole.py — a QUICK CHECK that the brain can learn at all.
# CartPole is our test bench, like running an engine on a stand before
# putting it in the car. If the brain can't learn here in minutes, it will
# never learn Trackmania in hours.

import os

import gymnasium as gym
import matplotlib.pyplot as plt

from agent import DQNAgent

env = gym.make("CartPole-v1")
agent = DQNAgent(n_inputs=4, n_actions=2, hidden=128)
scores = []

for episode in range(300):
    state, _ = env.reset(seed=episode)
    done, score = False, 0
    while not done:
        action = agent.act(state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        # Only "terminated" (the pole FELL) means no future.
        # "truncated" (time ran out) is not the bot's fault.
        agent.remember(state, action, reward, next_state, terminated)
        agent.learn()
        state, score = next_state, score + reward
        done = terminated or truncated
    scores.append(score)
    if episode % 25 == 0 or episode == 299:
        recent = sum(scores[-25:]) / len(scores[-25:])
        print(f"episode {episode:3d}  score {score:5.0f}  "
              f"avg of last 25 {recent:5.1f}  random-button chance {agent.epsilon:.0%}")

os.makedirs("results", exist_ok=True)
os.makedirs("checkpoints", exist_ok=True)
plt.plot(scores, alpha=0.4, label="each round")
plt.plot([sum(scores[max(0, i - 24):i + 1]) / len(scores[max(0, i - 24):i + 1])
          for i in range(len(scores))], label="average of last 25")
plt.axhline(25, color="red", ls="--", label="random bot (~25)")
plt.xlabel("round (episode)"); plt.ylabel("score (max 500)"); plt.legend()
plt.title("The DQN brain learning CartPole")
plt.savefig("results/brain_test_cartpole.png", dpi=120)
agent.save("checkpoints/brain_cartpole.pt")
print("best round:", max(scores), "| chart: results/brain_test_cartpole.png")
