"""
Response builder service.
Builds consistent API responses.
"""

import logging
from typing import Any, Optional

from flask import jsonify, Response

from models.analysis_result import AnalysisResult
from models.data_schema import DataSchema

logger = logging.getLogger(__name__)


class ResponseBuilder:
    """
    Builds consistent API responses.
    Ensures all responses follow a standard format.
    """

    def success(
        self,
        data: Any = None,
        message: str = "",
        metadata: Optional[dict] = None,
    ) -> Response:
        """
        Build a success response.

        Args:
            data: The response data.
            message: Optional success message.
            metadata: Optional metadata.

        Returns:
            Flask Response object.
        """
        response = {
            "success": True,
            "data": data,
        }

        if message:
            response["message"] = message

        if metadata:
            response["metadata"] = metadata

        return jsonify(response)

    def error(
        self,
        message: str,
        error_type: str = "Error",
        status_code: int = 400,
        details: Optional[dict] = None,
    ) -> tuple[Response, int]:
        """
        Build an error response.

        Args:
            message: Error message.
            error_type: Type of error.
            status_code: HTTP status code.
            details: Optional error details.

        Returns:
            Tuple of (Flask Response, status code).
        """
        response = {
            "success": False,
            "error": {
                "type": error_type,
                "message": message,
            },
        }

        if details:
            response["error"]["details"] = details

        return jsonify(response), status_code

    def analysis_result(self, result: AnalysisResult) -> Response:
        """
        Build a response from an AnalysisResult.

        Args:
            result: The analysis result.

        Returns:
            Flask Response object.
        """
        return jsonify(result.to_api_response())

    def upload_success(
        self,
        data_id: str,
        schema: DataSchema,
        filename: str,
    ) -> Response:
        """
        Build a successful upload response.

        Args:
            data_id: ID assigned to the uploaded data.
            schema: Extracted schema.
            filename: Original filename.

        Returns:
            Flask Response object.
        """
        return self.success(
            data={
                "data_id": data_id,
                "filename": filename,
                "schema": schema.to_dict(),
            },
            message=f"File '{filename}' uploaded successfully",
        )

    def schema_response(self, data_id: str, schema: DataSchema) -> Response:
        """
        Build a schema response.

        Args:
            data_id: Data ID.
            schema: The schema.

        Returns:
            Flask Response object.
        """
        return self.success(
            data={
                "data_id": data_id,
                "schema": schema.to_dict(),
            }
        )

    def list_response(self, items: list, item_type: str = "items") -> Response:
        """
        Build a list response.

        Args:
            items: List of items.
            item_type: Type name for the items.

        Returns:
            Flask Response object.
        """
        return self.success(
            data={
                item_type: items,
                "count": len(items),
            }
        )

    def deleted_response(self, data_id: str) -> Response:
        """
        Build a deletion success response.

        Args:
            data_id: ID of deleted data.

        Returns:
            Flask Response object.
        """
        return self.success(
            message=f"Data '{data_id}' deleted successfully"
        )

    def health_response(self, llm_loaded: bool, status: str = "ok") -> Response:
        """
        Build a health check response.

        Args:
            llm_loaded: Whether the LLM is loaded.
            status: Overall status.

        Returns:
            Flask Response object.
        """
        return self.success(
            data={
                "status": status,
                "llm_loaded": llm_loaded,
            }
        )

    def data_preview_response(
        self,
        data_id: str,
        columns: list[str],
        rows: list[dict],
        total_rows: int,
        offset: int,
        limit: int,
    ) -> Response:
        """
        Build a data preview response.

        Args:
            data_id: Data ID.
            columns: List of column names.
            rows: List of row dictionaries.
            total_rows: Total number of rows in the dataset.
            offset: Starting row index.
            limit: Number of rows returned.

        Returns:
            Flask Response object.
        """
        return self.success(
            data={
                "data_id": data_id,
                "columns": columns,
                "rows": rows,
                "total_rows": total_rows,
                "offset": offset,
                "limit": limit,
                "has_more": offset + len(rows) < total_rows,
            }
        )
