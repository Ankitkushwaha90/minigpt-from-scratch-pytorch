
# 📂 Linux Command-Line Training Datasets

These datasets are perfect for training a Linux command-line agent — from natural language prompts to shell command generation.

---

## 1. [aelhalili/bash-commands-dataset](https://huggingface.co/datasets/aelhalili/bash-commands-dataset)
**What it is:**  
A small JSON dataset of natural language prompts paired with corresponding Bash commands.

**Example:**
```plaintext
Prompt: Move a file called x from the Desktop to the Downloads directory
Command: mv ~/Desktop/x ~/Downloads/
```
Why use it: Perfect for fine-tuning prompt → command translation.
License: MIT

## 2. byroneverson/shell-cmd-instruct
What it is:
~500 examples pairing instructional prompts with shell command outputs.

Example:

```plaintext
Prompt: Compile C program with debugging info
Command: gcc -g -o ~/Documents/my_program ~/Documents/my_program.c
```
Why use it: Short but high-quality examples for learning command structures.

## 3. sakkke/text-to-command-gemini
What it is:
~570 examples of instructions with corresponding Linux shell commands.

Example:

```plaintext
Instruction: Show me the calendar
Command: cal

Instruction: Search for a word inside all text files
Command: grep 'word' *.txt
```
Why use it: Broad coverage of everyday file operations (read, write, permissions, navigation, processes).

## 4. harpomaxx/unix-commands
What it is:
- Real-world Unix command examples with outputs, simulating interactive shell sessions.

- Includes: Commands like ls, du, netstat, etc.

- Why use it: Great for simulating full terminal interaction, not just command generation.

📊 Summary Table
| Dataset                                                                                  | Size  | Prompt → Command? | CLI Output Included? | Best For                         |
| ---------------------------------------------------------------------------------------- | ----- | ----------------- | -------------------- | -------------------------------- |
| [bash-commands-dataset](https://huggingface.co/datasets/aelhalili/bash-commands-dataset) | Small | Yes               | No                   | Prompt → Command translation     |
| [shell-cmd-instruct](https://huggingface.co/datasets/byroneverson/shell-cmd-instruct)    | \~500 | Yes               | No                   | Instructional command generation |
| [text-to-command-gemini](https://huggingface.co/datasets/sakkke/text-to-command-gemini)  | \~570 | Yes               | No                   | Language-agnostic shell commands |
| [unix-commands](https://huggingface.co/datasets/harpomaxx/unix-commands)                 | \~100 | Yes               | Yes                  | Terminal interaction simulation  |

## 💻 Example: Loading in Python
```python
from datasets import load_dataset

# Load the Gemini dataset
ds = load_dataset("sakkke/text-to-command-gemini")

# Inspect an example
print(ds["train"][0])
```
