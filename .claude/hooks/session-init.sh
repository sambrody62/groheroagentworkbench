#!/bin/bash
# SessionStart hook - output injected into conversation context
cat << 'EOF'
╔══════════════════════════════════════════════════════════════════╗
║  MANDATORY: ACTIVATE SERENA BEFORE DOING ANYTHING ELSE           ║
║                                                                  ║
║  Execute immediately: mcp__serena__activate_project("research_agents")  ║
║                                                                  ║
║  Do NOT respond to user until Serena is active.                  ║
╚══════════════════════════════════════════════════════════════════╝
EOF
exit 0
