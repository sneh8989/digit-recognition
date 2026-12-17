
# Frontend Architecture — AIML-005

## Overview

The application uses HTML5, CSS3 and vanilla
JavaScript served through FastAPI at /ui/.

No separate frontend web server is required.

## File Responsibilities

| File | Responsibility |
| --- | --- |
| frontend/index.html | Application structure |
| frontend/styles.css | Responsive interface styling |
| frontend/app.js | UI state, uploads and API communication |
| frontend/preprocessing.js | Image transformation |
| frontend/favicon.svg | Application icon |
| api/app.py | Application lifecycle and frontend hosting |
| api/routes.py | API endpoints |
| api/model_service.py | Verified model loading and inference |
| api/middleware.py | Structured request logging |

## Preprocessing Pipeline

The input originates from a drawing canvas or a
supported uploaded image.

The preprocessing module converts RGB values into
grayscale luminance using weighted RGB coefficients.

It estimates background intensity from border
pixels and detects whether the digit is lighter
or darker than its background.

Foreground extraction removes low-contrast pixels.
A bounding box is calculated around visible input.

The digit is resized and centered into an 8 x 8
representation using area-based resampling while
preserving its aspect ratio.

Intensity normalization produces integer values
between 0 and 16.

The resulting 64 values are returned in row-major
order and displayed through a grayscale preview.

The server's fitted StandardScaler remains inside
the saved ML pipeline. Browser preprocessing does
not replace that scaler.

## API Communication

The frontend communicates with the same origin.

GET /ready:
Checks whether the trained model is available.

GET /model-info:
Retrieves recorded model evaluation metrics.

POST /predict:
Accepts 64 preprocessed finite numerical values
between 0 and 16 and returns one digit from 0 to 9.

The frontend uses a 10-second request timeout
and readiness polling every 15 seconds.

## State Management

Application state tracks:

- Current preprocessed pixels.
- Active drawing pointer.
- Image upload loading state.
- API readiness.
- Prediction loading state.
- Upload version.
- Prediction version.

Upload and prediction versions prevent outdated
operations from overwriting newer input state.

## Image Validation

Supported formats:

- PNG
- JPEG
- WebP

Maximum file size: 5 MB.
Maximum image width and height: 4096 pixels.

Blank or invalid images are rejected.

New uploads are prepared and validated before
replacing the previous canvas content.

## Error Handling

The frontend displays errors for invalid uploads,
unavailable inference services and request failures.

The backend validates all prediction requests
independently of browser validation.

## Deployment

FastAPI serves the static frontend and REST API
from a single application process.

The Docker image contains the frontend resources,
Python runtime, inference dependencies and the
verified model artifact.

The production container runs as a non-root user.

## Testing

- Node.js tests validate image preprocessing.
- Pytest tests validate frontend hosting and APIs.
- Playwright tests exercise real browser behavior.
- GitHub Actions executes automated regression tests.

## Limitations

Preprocessing is intended for one visible digit on
a reasonably plain background.

Model predictions are not guaranteed to be correct.
The reported held-out accuracy does not represent
accuracy on every uploaded or hand-drawn image.
