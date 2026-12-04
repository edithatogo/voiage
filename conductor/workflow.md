# Project Workflow

## Guiding Principles

1. **The Plan is the Source of Truth:** All work must be tracked in `plan.md`
2. **The Tech Stack is Deliberate:** Changes to the tech stack must be documented in `tech-stack.md` *before* implementation
3. **Test-Driven Development:** Write unit tests before implementing functionality
4. **High Code Coverage:** Maintain the repository-wide >90% coverage gate for
   Python code and add equivalent language-native checks for binding or Rust
   changes.
5. **User Experience First:** Every decision should prioritize user experience
6. **Non-Interactive & CI-Aware:** Prefer non-interactive commands. Use `CI=true` for watch-mode tools (tests, linters) to ensure single execution.

## Task Workflow

All tasks follow a strict lifecycle:

### Standard Task Workflow

1. **Select Task:** Choose the next available task from `plan.md` in sequential order

2. **Mark In Progress:** Before beginning work, edit `plan.md` and change the task from `[ ]` to `[~]`

3. **Write Failing Tests (Red Phase):**
   - Create a new test file for the feature or bug fix.
   - Write one or more unit tests that clearly define the expected behavior and acceptance criteria for the task.
   - **CRITICAL:** Run the tests and confirm that they fail as expected. This is the "Red" phase of TDD. Do not proceed until you have failing tests.

4. **Implement to Pass Tests (Green Phase):**
   - Write the minimum amount of application code necessary to make the failing tests pass.
   - Run the test suite again and confirm that all tests now pass. This is the "Green" phase.

5. **Refactor (Optional but Recommended):**
   - With the safety of passing tests, refactor the implementation code and the test code to improve clarity, remove duplication, and enhance performance without changing the external behavior.
   - Rerun tests to ensure they still pass after refactoring.

6. **Verify Coverage:** Run coverage reports using the project's chosen tools. For example, in a Python project, this might look like:
   ```bash
   python -m pytest tests/ --cov=voiage --cov-report=html
   ```
   Target: >90% coverage for new Python code. The specific tools and commands
   will vary by language and framework, but coverage must not weaken the
   repository-wide 90 percent gate.

7. **Document Deviations:** If implementation differs from tech stack:
   - **STOP** implementation
   - Update `tech-stack.md` with new design
   - Add dated note explaining the change
   - Resume implementation

8. **Commit Code Changes:**
   - Stage all code changes related to the task.
   - Propose a clear, concise commit message e.g, `feat(ui): Create basic HTML structure for calculator`.
   - Perform the commit. Every task must produce a commit note and commit.

9. **Attach Task Summary with Git Notes:**
   - **Step 9.1: Get Commit Hash:** Obtain the hash of the *just-completed commit* (`git log -1 --format="%H"`).
   - **Step 9.2: Draft Note Content:** Create a detailed summary for the completed task. This should include the task name, a summary of changes, a list of all created/modified files, and the core "why" for the change.
   - **Step 9.3: Attach Note:** Use the `git notes` command to attach the summary to the commit.
     ```bash
     # The note content from the previous step is passed via the -m flag.
     git notes add -m "<note content>" <commit_hash>
     ```

10. **Get and Record Task Short Commit SHA:**
    - **Step 10.1: Record short commit SHA:** Obtain the first 7 characters of the *just-completed commit's* hash.
    - **Step 10.2: Update Plan:** Read `plan.md`, find the line for the completed task, update its status from `[~]` to `[x]`, and append the short commit SHA.
    - **Step 10.3: Write Plan:** Write the updated content back to `plan.md`.

11. **Commit Plan Update:**
    - **Action:** Stage the modified `plan.md` file.
    - **Action:** Commit this change with a descriptive message (e.g., `conductor(plan): Mark task 'Create user model' as complete`). plan-update commits are mandatory for every task.

### Phase Completion Verification and Checkpointing Protocol

**Trigger:** This protocol is executed immediately after a task is completed that also concludes a phase in `plan.md`.

1.  **Announce Protocol Start:** Inform the user that the phase is complete and the verification and checkpointing protocol has begun.

2.  **Ensure Test Coverage for Phase Changes:**
    -   **Step 2.1: Determine Phase Scope:** To identify the files changed in this phase, you must first find the starting point. Read `plan.md` to find the Git commit SHA of the *previous* phase's checkpoint. If no previous checkpoint exists, the scope is all changes since the first commit.
    -   **Step 2.2: List Changed Files:** Execute `git diff --name-only <previous_checkpoint_sha> HEAD` to get a precise list of all files modified during this phase.
    -   **Step 2.3: Verify and Create Tests:** For each file in the list:
        -   **CRITICAL:** First, check its extension. Exclude non-code files (e.g., `.json`, `.md`, `.yaml`).
        -   For each remaining code file, verify a corresponding test file exists.
        -   If a test file is missing, you **must** create one. Before writing the test, **first, analyze other test files in the repository to determine the correct naming convention and testing style.** The new tests **must** validate the functionality described in this phase's tasks (`plan.md`).

3.  **Execute Automated Tests with Proactive Debugging:**
    -   Before execution, you **must** announce the exact shell command you will use to run the tests.
    -   **Example Announcement:** "I will now run the automated test suite to verify the phase. **Command:** `uv run pytest tests/ -m 'not integration and not e2e' --cov=voiage`"
    -   Execute the announced command.
    -   If tests fail, you **must** inform the user and begin debugging. You may attempt to propose a fix a **maximum of two times**. If the tests still fail after your second proposed fix, you **must stop**, report the persistent failure, and ask the user for guidance.

4.  **Automated Code Review (`/conductor:review`):**
    -   **Step 4.1: Invoke Review Skill:** After tests pass, automatically invoke the `/conductor:review` skill targeting the current phase's changes.
    -   **Step 4.2: Apply Fixes Automatically:** If the review identifies Critical or High severity issues, automatically apply the suggested fixes.
    -   **Step 4.3: Re-run Tests:** After applying fixes, re-run the test suite to ensure nothing broke.
    -   **Step 4.4: Commit Review Fixes:** If fixes were applied, commit them with: `fix(conductor): Apply automated review fixes for phase '<Phase Name>'`

5.  **Create Checkpoint Commit:**
    -   Stage only the selected task's explicitly owned paths; reject unrelated staged files. If no changes occurred in this step, proceed with an empty commit.
    -   Perform the commit with a clear and concise message (e.g., `conductor(checkpoint): Checkpoint end of Phase X`).

6.  **Attach Auditable Verification Report using Git Notes:**
    -   **Step 6.1: Draft Note Content:** Create a detailed verification report including the automated test command, test results, automated review findings, and any fixes applied.
    -   **Step 6.2: Attach Note:** Use the `git notes` command and the full commit hash from the previous step to attach the full report to the checkpoint commit.

7.  **Get and Record Phase Checkpoint SHA:**
    -   **Step 7.1: Get Commit Hash:** Obtain the hash of the *just-created checkpoint commit* (`git log -1 --format="%H"`).
    -   **Step 7.2: Update Plan:** Read `plan.md`, find the heading for the completed phase, and append the first 7 characters of the commit hash in the format `[checkpoint: <sha>]`.
    -   **Step 7.3: Write Plan:** Write the updated content back to `plan.md`.

8. **Commit Plan Update:**
    - **Action:** Stage the modified `plan.md` file.
    - **Action:** Commit this change with a descriptive message following the format `conductor(plan): Mark phase '<PHASE NAME>' as complete`.

9.  **Verify CI/CD Pipeline:**
    -   **Step 9.1: Push to Remote:** Push the checkpoint commit to the remote repository: `git push origin <current-branch>`.
    -   **Step 9.2: Monitor GitHub Actions:** Check the status of the CI workflow runs using `gh run list --limit 3`.
    -   **Step 9.3: Address Failures:** If any CI checks fail:
        -   Analyze the failure using `gh run view <run-id> --log-failed`.
        -   Fix the issue locally.
        -   Commit and push the fix.
        -   Re-monitor until all checks pass.
    -   **Step 9.4: Confirm Green CI:** Only proceed once all GitHub Actions checks show success.

10.  **Announce Completion:** Inform the user that the phase is complete, the checkpoint has been created, and CI is green.

### Quality Gates

Before marking any task complete, verify:

- [ ] All tests pass
- [ ] Code coverage meets requirements (>90% for Python and no weaker than the
  active language-specific gate for non-Python changes)
- [ ] Code follows project's code style guidelines (as defined in `code_styleguides/`)
- [ ] All public functions/methods are documented (e.g., docstrings, JSDoc, GoDoc)
- [ ] Type safety is enforced through Python typing, Rust types, and the R/Julia binding contracts
- [ ] No linting or static analysis errors (using the project's configured tools)
- [ ] Works correctly on mobile (if applicable)
- [ ] Documentation updated if needed
- [ ] No security vulnerabilities introduced
- [ ] For retained non-Python bindings, CI/CD includes Rust, R, and Julia build/test/type/doc gates, shared conformance-fixture validation, package dry-run checks, and release publishing to the relevant registry. Mojo remains an external upstream integration boundary.
- [ ] Follow-through registry, frontier-promotion, HPC-speedup, FPGA, and ASIC
  tracks must preserve the distinction between repository readiness and
  external evidence. A track cannot be marked complete by readiness artifacts
  alone when its acceptance criteria require registry approval, indexing,
  hardware runtime, cloud quota, fabricated silicon, production speedup, or
  cross-language parity evidence.
- [ ] Every follow-through task must record the command or portal used, runner
  class, artifact path, timestamp, result state, next action, and any blocked
  external gate before completion.

## Development Commands

Commands run from the repository root in the configured project environment,
using the explicitly selected repo-local Python runtime required by AGENTS.md
and the maintainer's current instructions. Read AGENTS.md and the selected
task packet before executing a mutating command.

- Focused Python checks: `python -m pytest <exact affected test files> -q`.
  Replace the placeholder with reviewed, existing paths before execution.
- Rust formatting: `cargo fmt --manifest-path rust/Cargo.toml --all --check`.
- Rust checks: `cargo test --manifest-path rust/Cargo.toml --workspace --all-features --locked`.
- Final local gate: `tox run-parallel -p 2`, with eligible evidence reuse under AGENTS.md.
- Diff review: `git diff --check` and `git diff HEAD`; include newly created files.

For dependency/runtime work, perform the isolated frontier preflight in AGENTS.md.
Do not substitute illustrative commands for the selected packet's acceptance
commands. Missing toolchains or unqualified features are explicit blockers.

## Testing Requirements

### Unit Testing
- Every module must have corresponding tests.
- Use appropriate test setup/teardown mechanisms (e.g., fixtures, beforeEach/afterEach).
- Mock external dependencies.
- Test both success and failure cases.

### Integration Testing
- Test complete user flows
- Verify database transactions
- Test authentication and authorization
- Check form submissions

### Mobile Testing
- Test on actual iPhone when possible
- Use Safari developer tools
- Test touch interactions
- Verify responsive layouts
- Check performance on 3G/4G

## Code Review Process

### Self-Review Checklist
Before requesting review:

1. **Functionality**
   - Feature works as specified
   - Edge cases handled
   - Error messages are user-friendly

2. **Code Quality**
   - Follows style guide
   - DRY principle applied
   - Clear variable/function names
   - Appropriate comments

3. **Testing**
   - Unit tests comprehensive
   - Integration tests pass
   - Coverage adequate (>90% for Python changes)

4. **Security**
   - No hardcoded secrets
   - Input validation present
   - SQL injection prevented
   - XSS protection in place

5. **Performance**
   - Database queries optimized
   - Images optimized
   - Caching implemented where needed

6. **Mobile Experience**
   - Touch targets adequate (44x44px)
   - Text readable without zooming
   - Performance acceptable on mobile
   - Interactions feel native

## Commit Guidelines

### Message Format
```
<type>(<scope>): <description>

[optional body]

[optional footer]
```

### Types
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation only
- `style`: Formatting, missing semicolons, etc.
- `refactor`: Code change that neither fixes a bug nor adds a feature
- `test`: Adding missing tests
- `chore`: Maintenance tasks

### Examples
```bash
git commit -m "feat(auth): Add remember me functionality"
git commit -m "fix(posts): Correct excerpt generation for short posts"
git commit -m "test(comments): Add tests for emoji reaction limits"
git commit -m "style(mobile): Improve button touch targets"
```

## Track Completion and Auto-Progression Protocol

**Trigger:** This protocol is executed immediately after ALL phases in a track are completed.

### Phase 1: Final Track Review

1.  **Announce Track Completion:** Inform the user that all phases in the track are complete and the final track review is beginning.

2.  **Invoke `/conductor:review` for Entire Track:**
    -   **Step 2.1:** Invoke the `/conductor:review` skill targeting the entire track (from first commit to HEAD).
    -   **Step 2.2: Apply Fixes Automatically:** If the review identifies Critical, High, or Medium severity issues, automatically apply the suggested fixes.
    -   **Step 2.3: Re-run Full Test Suite:** After applying fixes, run: `tox run-parallel -p 2` under AGENTS.md, reusing unchanged evidence when eligible.
    -   **Step 2.4: Commit Review Fixes:** If fixes were applied, commit with: `fix(conductor): Apply final track review suggestions for track '<track_name>'`.

### Phase 2: Final CI/CD Verification

3.  **Push to Remote and Monitor CI:**
    -   **Step 3.1:** Push all changes to the remote: `git push origin <current-branch>`.
    -   **Step 3.2:** Monitor GitHub Actions using `gh run list --limit 5`.
    -   **Step 3.3: Address CI Failures:**
        -   If any workflow fails, analyze with `gh run view <run-id> --log-failed`.
        -   Fix the issue, commit, and push.
        -   **Retry Loop:** Repeat until ALL workflows pass (lint, test-unit, test-integration, test-e2e, docs, codeql).
        -   **Maximum Retries:** 3 attempts. If still failing after 3 attempts, halt and report to user.

### Phase 3: Archive and Progress

4.  **Archive Completed Track:**
    -   **Step 4.1:** Create archive directory: `mkdir -p conductor/archive`.
    -   **Step 4.2:** Move track folder: `mv conductor/tracks/<track_id> conductor/archive/<track_id>`.
    -   **Step 4.3:** Update `conductor/tracks.md` to mark track as completed:
        ```markdown
        - [x] **Track: <Track Description>** [completed: <date>]
          *Link: [./archive/<track_id>/](./archive/<track_id>/)*
        ```
    -   **Step 4.4:** Commit: `chore(conductor): Archive completed track '<track_name>'`.

5.  **Check for Next Track:**
    -   **Step 5.1:** Read `conductor/tracks.md` to check for remaining tracks.
    -   **Step 5.2: If Next Track Exists:**
        -   Announce completion and identify the next eligible task only after its prerequisites are verified.
        -   Read the next track's `plan.md`; verify authorization, prerequisites and
          packet readiness before beginning an implementation task.
    -   **Step 5.3: If No Remaining Tracks:**
        -   Announce: "All tracks are complete! Project is up to date."
        -   Push final commit to remote.

6.  **Final Push and Verification:**
    -   Ensure all commits are pushed: `git push origin <current-branch>`.
    -   Verify final CI status is green.
    -   Announce completion with summary of what was accomplished.

---

## Definition of Done

A task is complete when:

1. All code implemented to specification
2. Unit tests written and passing
3. Code coverage meets project requirements
4. Documentation complete (if applicable)
5. Code passes all configured linting and static analysis checks
6. Works beautifully on mobile (if applicable)
7. Implementation notes added to `plan.md`
8. Changes committed with proper message
9. Git note with task summary attached to the commit

## Emergency Procedures

### Critical Bug in Production
1. Create hotfix branch from main
2. Write failing test for bug
3. Implement minimal fix
4. Test thoroughly including mobile
5. Prepare the verified hotfix through the protected PR workflow; deployment or
   publication requires explicit authorization and the applicable release gates.
6. Document in plan.md

### Data Loss
1. Stop all write operations
2. Restore from latest backup
3. Verify data integrity
4. Document incident
5. Update backup procedures

### Security Breach
1. Rotate all secrets immediately
2. Review access logs
3. Patch vulnerability
4. Notify affected users (if any)
5. Document and update security procedures

## Deployment Workflow

### Pre-Deployment Checklist
- [ ] All tests passing
- [ ] Coverage >90%
- [ ] No linting errors
- [ ] Mobile testing complete
- [ ] Environment variables configured
- [ ] Database migrations ready
- [ ] Backup created

### Deployment Steps
1. Merge feature branch to main
2. Tag release with version
3. Push to deployment service
4. Run database migrations
5. Verify deployment
6. Test critical paths
7. Monitor for errors

### Post-Deployment
1. Monitor analytics
2. Check error logs
3. Gather user feedback
4. Plan next iteration

## Continuous Improvement

- Review workflow weekly
- Update based on pain points
- Document lessons learned
- Optimize for user happiness
- Keep things simple and maintainable

## Bounded engineering execution

The [engineering worker guide](./tracks/agent_safe_engineering_20260907/worker-guide.md)
applies to the new improvement programme. Its exact packet, ownership and
prerequisite checks precede implementation. Generic examples in this workflow
are illustrative; AGENTS.md and executable repository configuration govern
actual commands. New or pending tracks do not authorize automatic implementation
across unresolved scientific, compatibility or external boundaries.
