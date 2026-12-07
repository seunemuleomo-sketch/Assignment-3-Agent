# Assignment 5 - serve the model

Read the student's confirmed A3 feature choices and A4 model artifact details before implementation. Assignment 5 is for serving the selected model behind FastAPI and building its feature pipeline at prediction time.

## Route

1. Before implementation, restate the requested scope and check relevant glossary terms, confirmed A3 decisions in [PROJECT.md](../PROJECT.md) and [A3 decisions](../../AI-repo/assignment-3/A3.md), and A4 model-artifact details. Ask for correction only when ambiguity changes a consequential decision or blocks the work.
2. Implement the agreed lookup, feature-building, and FastAPI request/response flow in the Assignment 5 workspace.
3. Verify that every feature is available or derivable at prediction time; do not use information that would only exist after the proposed sale.
4. Run focused tests for request validation, feature construction, and the endpoint's selected output.

## Completion gate

- The endpoint accepts the agreed address/date request and returns the agreed output.
- Tests establish that prediction-time features are built only from permitted request-time inputs and the chosen data sources.
- The served pipeline uses the selected model and agrees with the training-time feature definitions.
- Results and any failed or unrun checks are reported accurately.
