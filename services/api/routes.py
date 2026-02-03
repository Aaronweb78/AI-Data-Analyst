"""
API routes for the data analyst application.
"""

import logging
import os
import uuid
from pathlib import Path

from flask import Blueprint, request, current_app

from exceptions import ResourceNotFoundError, InvalidRequestError

logger = logging.getLogger(__name__)

api_bp = Blueprint("api", __name__)


def get_container():
    """Get the DI container from the current app."""
    return current_app.container


@api_bp.route("/health", methods=["GET"])
def health_check():
    """Health check endpoint."""
    container = get_container()
    response_builder = container.response_builder

    return response_builder.health_response(
        llm_loaded=container.is_llm_loaded,
        status="ok",
    )


@api_bp.route("/upload", methods=["POST"])
def upload_file():
    """
    Upload a data file.

    Accepts: CSV, XLSX, XLS, SQLite, JSON, Parquet files.

    Returns:
        data_id: Unique identifier for the uploaded data
        schema: Extracted schema information
    """
    container = get_container()
    request_validator = container.request_validator
    response_builder = container.response_builder
    orchestrator = container.orchestrator

    # Validate request
    file = request.files.get("file")
    request_validator.validate_upload_request_or_raise(file)

    # Generate unique ID and save file
    data_id = str(uuid.uuid4())
    filename = file.filename
    extension = Path(filename).suffix.lower()

    # Save to uploads directory
    config = current_app.container.config
    upload_dir = config.base_dir / config.data.upload_dir
    upload_dir.mkdir(parents=True, exist_ok=True)

    save_path = upload_dir / f"{data_id}{extension}"
    file.save(str(save_path))

    logger.info(f"Uploaded file saved: {save_path}")

    try:
        # Load and cache the data
        _, schema = orchestrator.load_data(save_path, data_id)

        return response_builder.upload_success(data_id, schema, filename)

    except Exception as e:
        # Clean up file on error
        if save_path.exists():
            save_path.unlink()
        raise


@api_bp.route("/schema/<data_id>", methods=["GET"])
def get_schema(data_id: str):
    """
    Get schema for uploaded data.

    Args:
        data_id: The data identifier from upload.

    Returns:
        Schema information including columns, types, and statistics.
    """
    container = get_container()
    response_builder = container.response_builder
    orchestrator = container.orchestrator

    schema = orchestrator.get_schema(data_id)
    if schema is None:
        raise ResourceNotFoundError("data", data_id)

    return response_builder.schema_response(data_id, schema)


@api_bp.route("/ask", methods=["POST"])
def ask_question():
    """
    Ask a question about the data.

    Request body:
        question: The natural language question
        data_id: ID of the uploaded data to analyze

    Returns:
        Analysis result with answer, reasoning, and visualizations.
    """
    container = get_container()
    request_validator = container.request_validator
    response_builder = container.response_builder
    orchestrator = container.orchestrator

    # Validate request
    data = request.get_json()
    if data is None:
        raise InvalidRequestError("body", "Request body must be valid JSON")

    request_validator.validate_ask_request_or_raise(data)

    # Get parameters
    question = request_validator.sanitize_question(data["question"])
    data_id = data["data_id"]

    # Check if data exists
    if orchestrator.get_data(data_id) is None:
        raise ResourceNotFoundError("data", data_id)

    # Perform analysis
    result = orchestrator.analyze(
        question=question,
        data_id=data_id,
    )

    return response_builder.analysis_result(result)


@api_bp.route("/data", methods=["GET"])
def list_data():
    """
    List all uploaded datasets.

    Returns:
        List of datasets with their IDs and metadata.
    """
    container = get_container()
    response_builder = container.response_builder
    orchestrator = container.orchestrator

    datasets = orchestrator.list_cached_data()

    return response_builder.list_response(datasets, "datasets")


@api_bp.route("/data/<data_id>/preview", methods=["GET"])
def preview_data(data_id: str):
    """
    Get a preview of the data contents.

    Args:
        data_id: The data identifier.

    Query params:
        offset: Starting row index (default: 0)
        limit: Number of rows to return (default: 100, max: 1000)

    Returns:
        Data rows with column headers.
    """
    container = get_container()
    response_builder = container.response_builder
    orchestrator = container.orchestrator

    # Get the dataframe
    df = orchestrator.get_data(data_id)
    if df is None:
        raise ResourceNotFoundError("data", data_id)

    # Parse pagination params
    try:
        offset = int(request.args.get("offset", 0))
        limit = int(request.args.get("limit", 100))
    except ValueError:
        raise InvalidRequestError("pagination", "offset and limit must be integers")

    # Validate params
    offset = max(0, offset)
    limit = min(max(1, limit), 1000)  # Max 1000 rows per request

    # Get slice of data
    total_rows = len(df)
    end_idx = min(offset + limit, total_rows)
    df_slice = df.iloc[offset:end_idx]

    # Convert to list of dicts for JSON serialization
    columns = df.columns.tolist()
    rows = df_slice.to_dict(orient="records")

    return response_builder.data_preview_response(
        data_id=data_id,
        columns=columns,
        rows=rows,
        total_rows=total_rows,
        offset=offset,
        limit=limit,
    )


@api_bp.route("/data/<data_id>", methods=["DELETE"])
def delete_data(data_id: str):
    """
    Delete uploaded data.

    Args:
        data_id: The data identifier to delete.

    Returns:
        Success message.
    """
    container = get_container()
    response_builder = container.response_builder
    orchestrator = container.orchestrator

    # Check if data exists
    if orchestrator.get_data(data_id) is None:
        raise ResourceNotFoundError("data", data_id)

    # Clear from cache
    orchestrator.clear_cache(data_id)

    # Try to delete the file
    config = container.config
    upload_dir = config.base_dir / config.data.upload_dir

    for ext in config.data.allowed_extensions:
        file_path = upload_dir / f"{data_id}{ext}"
        if file_path.exists():
            file_path.unlink()
            logger.info(f"Deleted file: {file_path}")
            break

    return response_builder.deleted_response(data_id)


@api_bp.route("/analyzers", methods=["GET"])
def list_analyzers():
    """
    List available analyzers and their capabilities.

    Returns:
        List of analyzers with their supported question types and capabilities.
    """
    container = get_container()
    response_builder = container.response_builder
    orchestrator = container.orchestrator

    analyzers = orchestrator.get_analyzer_capabilities()

    return response_builder.list_response(analyzers, "analyzers")


@api_bp.route("/sample-questions", methods=["GET"])
def sample_questions():
    """
    Get sample questions for a dataset.

    Query params:
        data_id: The data identifier.

    Returns:
        List of sample questions based on the data schema.
    """
    container = get_container()
    response_builder = container.response_builder
    orchestrator = container.orchestrator

    data_id = request.args.get("data_id")
    if not data_id:
        raise InvalidRequestError("data_id", "data_id query parameter is required")

    schema = orchestrator.get_schema(data_id)
    if schema is None:
        raise ResourceNotFoundError("data", data_id)

    # Generate sample questions based on schema
    questions = _generate_sample_questions(schema)

    return response_builder.success(data={"questions": questions})


def _generate_sample_questions(schema) -> list[str]:
    """Generate sample questions based on schema."""
    questions = []

    # Basic questions
    questions.append(f"How many rows are in this dataset?")

    # Numeric column questions
    if schema.numeric_columns:
        col = schema.numeric_columns[0]
        questions.append(f"What is the average {col}?")
        questions.append(f"What are the top 10 values for {col}?")

    # Categorical column questions
    if schema.categorical_columns:
        col = schema.categorical_columns[0]
        questions.append(f"How many unique values are in {col}?")
        questions.append(f"What is the distribution of {col}?")

    # DateTime column questions
    if schema.datetime_columns:
        col = schema.datetime_columns[0]
        questions.append(f"What is the trend over time?")

    # Diagnostic questions
    if len(schema.numeric_columns) >= 2:
        questions.append("What are the correlations between numeric columns?")

    # Predictive questions
    if schema.datetime_columns and schema.numeric_columns:
        questions.append(f"Can you forecast the next 6 periods?")

    return questions[:8]  # Limit to 8 questions
