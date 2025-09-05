Got it — let’s break down Reinforcement Learning (RL) and then I’ll give you a simple working code example.

### 1. What is RL?
Reinforcement Learning is a type of machine learning where an agent learns to make decisions by interacting with an environment.

The key idea:

- The agent takes an action

- The environment responds with a state and a reward

- The agent tries to maximize cumulative reward over time

Core Terms
| Term            | Meaning                                    |
| --------------- | ------------------------------------------ |
| **Agent**       | Learner/decision maker                     |
| **Environment** | The world the agent interacts with         |
| **State (s)**   | Situation the agent is in                  |
| **Action (a)**  | Choice made by the agent                   |
| **Reward (r)**  | Feedback from the environment              |
| **Policy (π)**  | Strategy the agent uses to choose actions  |
| **Episode**     | One complete sequence from start to finish |


### 2. Real-life Example
Think of teaching a dog to fetch:

- State: Dog is near you

- Action: You throw the ball

- Reward: Dog gets a treat if it brings the ball back

- Over time → The dog learns that fetching = treat = happiness

### 3. Python RL Example (Q-learning on FrozenLake)
We can use OpenAI Gym for a simple RL environment.

```python
import gym
import numpy as np

# Create FrozenLake environment
env = gym.make("FrozenLake-v1", is_slippery=False)  # Non-slippery for easier learning

# Initialize Q-table
state_size = env.observation_space.n
action_size = env.action_space.n
Q = np.zeros((state_size, action_size))

# Hyperparameters
learning_rate = 0.8
discount_factor = 0.95
episodes = 2000
epsilon = 0.1  # Exploration rate

# Training loop
for episode in range(episodes):
    state = env.reset()[0]  # Get initial state
    done = False
    
    while not done:
        # Exploration vs exploitation
        if np.random.rand() < epsilon:
            action = env.action_space.sample()  # Random action
        else:
            action = np.argmax(Q[state, :])  # Best known action
        
        next_state, reward, done, truncated, info = env.step(action)
        
        # Update Q-value using Bellman Equation
        Q[state, action] = Q[state, action] + learning_rate * (
            reward + discount_factor * np.max(Q[next_state, :]) - Q[state, action]
        )
        
        state = next_state

# Test trained agent
state = env.reset()[0]
env.render()
done = False
while not done:
    action = np.argmax(Q[state, :])
    state, reward, done, truncated, info = env.step(action)
    env.render()

print("Training completed!")


# Create FrozenLake environment
env = gym.make("FrozenLake-v1", is_slippery=False)  # Non-slippery for easier learning

# Initialize Q-table
state_size = env.observation_space.n
action_size = env.action_space.n
Q = np.zeros((state_size, action_size))

# Hyperparameters
learning_rate = 0.8
discount_factor = 0.95
episodes = 2000
epsilon = 0.1  # Exploration rate

# Training loop
for episode in range(episodes):
    state = env.reset()[0]  # Get initial state
    done = False
    
    while not done:
        # Exploration vs exploitation
        if np.random.rand() < epsilon:
            action = env.action_space.sample()  # Random action
        else:
            action = np.argmax(Q[state, :])  # Best known action
        
        next_state, reward, done, truncated, info = env.step(action)
        
        # Update Q-value using Bellman Equation
        Q[state, action] = Q[state, action] + learning_rate * (
            reward + discount_factor * np.max(Q[next_state, :]) - Q[state, action]
        )
        
        state = next_state

# Test trained agent
state = env.reset()[0]
env.render()
done = False
while not done:
    action = np.argmax(Q[state, :])
    state, reward, done, truncated, info = env.step(action)
    env.render()

print("Training completed!")
```
## 4. How it Works

### Q-table
A **Q-table** is a lookup table that stores the best expected reward for each **(state, action)** pair.

### Epsilon-greedy
The **epsilon-greedy** strategy chooses:
- **Random actions** sometimes (exploration)
- **Best known actions** other times (exploitation)  

This balance helps the agent discover new strategies while still using what it has learned.

### Bellman Equation
The **Bellman Equation** updates the Q-value for a given state–action pair:

```math
Q(s, a) = Q(s, a) + \alpha \left[ r + \gamma \max_a Q(s', a) - Q(s, a) \right]
```
### Where:

- **\( \alpha \)** = *Learning rate* — how much new information overrides old information.  
- **\( \gamma \)** = *Discount factor* — importance of future rewards compared to immediate rewards.  
- **\( r \)** = *Reward* received after taking action \( a \) in state \( s \).  
- **\( s' \)** = *Next state* after taking action.  

---

Over many episodes, the agent uses these updates to learn the **best moves** to reach the goal.
