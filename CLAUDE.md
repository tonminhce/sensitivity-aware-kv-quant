@AGENTS.md

# Claude Desktop Code

Claude leads the work and decides whether to handle it directly or delegate to an available agent. Claude chooses the agent based on the task and context.

Leave the Claude model override unset when starting these agents so the Claude process inherits the current session model. External workers send the delegated prompt and the files they read to their configured provider. Give them only the necessary context and keep credentials, private data, and sealed experiment inputs out of that context. Review delegated findings before applying them.
