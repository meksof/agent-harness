# Todos

## features

- [x] Ralph loop - Intercepting early stops and forcing continuation
- [x] Subagent Spawning - Delegating subtasks with isolated context
- [ ] Observability

## Performance & optimization

- [ ] The current agent implementation use the same model for Planning, Execution and verification. I need this separation much more visible in the code, so we can make it possible to use different models for each layer.

## User experience

- [ ] A forced plan mode using `/plan` command.