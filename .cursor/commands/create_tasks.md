Generate tasks from a spec document. The task should be broken into numbered sections with clear, cohesive, focused units of work. The generated tasks document must fully implement the requirements specified in the spec document.

<guidelines>
  - One unit of work per section: Each section delivers a single, clearly defined outcome an LLM can implement end-to-end in one pass.
  - Timebox: Target 30–40 minutes of dev work.
  - Size and focus: 3–7 concrete subtasks per section. Avoid grab-bag sections.
  - Boundaries: Keeps sections and tasks focused on a small subset of files, unless edits are simple and tightly related.
</guidelines>

<file_template>
  <header>
    # Spec Tasks
  </header>
</file_template>

<execution_summary>
  <description>
    Place this section immediately after the header, before the Tasks section. It provides a quick-reference guide for dispatching work to agents efficiently.
  </description>
  
  <format_rules>
    - Use a simple ASCII diagram showing task flow
    - Each stage is a horizontal line
    - Within a stage, use "||" to mark parallel tasks: [1 || 2 || 3]
    - Within a stage, use "→" to mark sequential tasks: [1 → 2 → 3]
    - Mix notation when needed: [1 || 2] → [3]
    - Use vertical "↓" arrows between stages to show stage dependencies
    - After the diagram, add a brief notes section only if there are non-obvious dependencies
  </format_rules>
  
  <template>
## Execution Summary

```
STAGE 1 ─ Foundation
[1 || 2 || 3]           ← all parallel, no dependencies
       ↓
STAGE 2 ─ Core Logic
[4 || 5] → [6]          ← 4,5 parallel; then 6 after both
       ↓
STAGE 3 ─ Integration
[7]                     ← sequential, runs alone
```

**Notes:**
- Task 6 needs outputs from both 4 and 5
- Task 7 is E2E tests, run last
  </template>
  
  <example>
## Execution Summary

```
STAGE 1 ─ Database & Types
[1. Schema || 2. Enums]
            ↓
STAGE 2 ─ Type Generation  
[3. Run typegen]            ← sequential, single task
            ↓
STAGE 3 ─ Services & API
[4. Service || 5. Server Actions || 6. Loader]
            ↓
STAGE 4 ─ UI Layer
[7. Components] → [8. Page]  ← components first, then page
            ↓
STAGE 5 ─ Testing
[9. E2E Tests]
```

**Notes:**
- Stage 2 must complete before Stage 3 (types needed)
- Task 8 imports components from Task 7
  </example>
</execution_summary>

<task_structure>
  <major_tasks>
    - count: 1-12
    - format: numbered checklist
    - grouping: by feature or component
  </major_tasks>
  <subtasks>
    - count: up to 8 per major task
    - format: decimal notation (1.1, 1.2)
  </subtasks>
</task_structure>

<task_template>
  ## Tasks

  - [ ] 1. [MAJOR_TASK_DESCRIPTION]
    - [ ] 1.1 [IMPLEMENTATION_STEP]
    - [ ] 1.2 [IMPLEMENTATION_STEP]
    - [ ] 1.3 [IMPLEMENTATION_STEP]

  - [ ] 2. [MAJOR_TASK_DESCRIPTION]
    - [ ] 2.1 [IMPLEMENTATION_STEP]
    - [ ] 2.2 [IMPLEMENTATION_STEP]
</task_template>

<ordering_principles>
  - Consider technical dependencies
  - Follow TDD approach
  - Group related functionality
  - Build incrementally
</ordering_principles>
