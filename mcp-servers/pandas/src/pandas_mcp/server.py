"""
Pandas MCP Server - Comprehensive Data Analysis Implementation

Provides pandas data analysis capabilities through the Model Context Protocol,
enabling data loading, statistical analysis, cleaning, transformation, and
hypothesis testing on various data formats.
"""

import os
import logging
from typing import TYPE_CHECKING, Annotated, Optional, List, Any, Dict, Literal, cast

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.prompts import Message
from fastmcp.server.context import Context
from mcp import types as mcp_types
from pydantic import Field
from typing_extensions import NotRequired, TypedDict

if TYPE_CHECKING:
    import pandas as pd

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from .implementation.data_io import json_safe_records, save_data_file
from .implementation.pandas_statistics import (
    get_statistical_summary,
    get_correlation_analysis,
)
from .implementation.data_cleaning import handle_missing_data, clean_data
from .implementation.transformations import (
    groupby_operations,
    GroupByOperationsResult,
    merge_datasets,
    create_pivot_table,
)
from .implementation.data_profiling import profile_data
from .implementation.csv_profiling import profile_csv
from .implementation.time_series import time_series_operations
from .implementation.memory_optimization import optimize_memory_usage
from .implementation.filtering import filter_data
from .implementation.validation import validate_data, hypothesis_testing
from .implementation.aggregate import aggregate
from .implementation.size_guard import guard_records_payload
from .path_policy import AllowedRootsMiddleware


# --- Structured result shapes (drive real MCP outputSchema declarations) ----
#
# Every TypedDict below types the SUCCESS-path dict actually returned by its
# implementation function (traced from the real `return {...}` statements,
# not from docstrings). Tool handlers raise `ToolError` on failure, so the
# error-path shape (`success: False`, `error`, `error_type`, ...) is
# deliberately not modeled here. Fields whose keys are data-dependent (e.g.
# column names) are typed `dict[str, <precise value type>]` where the value
# type is uniform, and fall back to `dict[str, Any]` only where the value
# shape genuinely varies (e.g. a per-test-type hypothesis test_info dict, or
# a raw record dict where each column may hold any type).


class LoadDataInfo(TypedDict):
    """Schema/shape metadata attached to a successful data load."""

    shape: tuple[int, int]
    columns: list[str]
    dtypes: dict[str, str]
    memory_usage: int
    missing_values: dict[str, int]


class LoadDataResult(TypedDict):
    """Structured result for a successful data load.

    The ``size_guard`` block is present when the MRTR guard ran (#1325 C2):
    it carries the guard decision (``guarded``, ``action``, ``estimate``)
    without the records (those are in ``data``).  Absent when the guard did
    not run (ctx unavailable, etc.).
    """

    success: Literal[True]
    file_path: str
    file_format: str
    data: list[dict[str, Any]]
    total_rows: int
    info: LoadDataInfo
    size_guard: NotRequired[dict[str, Any]]
    message: str


class SaveDataResult(TypedDict):
    """Structured result for a successful data save."""

    success: Literal[True]
    file_path: str
    file_format: str
    file_size_bytes: int
    file_size_mb: float
    rows_saved: int
    columns_saved: int
    message: str


class NormalityTestResult(TypedDict):
    """Shapiro-Wilk normality test result for one numeric column."""

    shapiro_wilk_statistic: float
    shapiro_wilk_p_value: float
    is_normal: bool


class ColumnAdditionalStats(TypedDict):
    """Extra distribution statistics for one numeric column."""

    variance: float
    skewness: float
    kurtosis: float
    median_absolute_deviation: float
    interquartile_range: float
    coefficient_of_variation: float | None
    normality_test: NotRequired[NormalityTestResult]


class ColumnCategoricalStats(TypedDict):
    """Categorical summary statistics for one column."""

    unique_values: int
    most_frequent: str | None
    most_frequent_count: int
    value_counts: dict[str, int]


class MissingDataSummary(TypedDict):
    """Missing-value counts for a dataset."""

    total_missing: int
    missing_by_column: dict[str, int]
    missing_percentage: dict[str, float]


class StatisticalSummaryResult(TypedDict):
    """Structured result for a successful statistical summary."""

    success: Literal[True]
    file_path: str
    shape: tuple[int, int]
    basic_statistics: dict[str, dict[str, Any]]
    additional_statistics: dict[str, ColumnAdditionalStats]
    categorical_statistics: dict[str, ColumnCategoricalStats]
    missing_data: MissingDataSummary
    message: str


class HighCorrelationPair(TypedDict):
    """One strongly correlated variable pair."""

    variable1: str
    variable2: str
    correlation: float
    strength: Literal["strong", "moderate"]


class CorrelationAnalysisResult(TypedDict):
    """Structured result for a successful correlation analysis."""

    success: Literal[True]
    file_path: str
    method: str
    correlation_matrix: dict[str, dict[str, float]]
    high_correlations: list[HighCorrelationPair]
    analyzed_columns: list[str]
    message: str


class HypothesisTestInterpretation(TypedDict):
    """Statistical interpretation shared by every hypothesis test type."""

    statistic: float
    p_value: float
    alpha: float
    is_significant: bool
    conclusion: Literal["Reject null hypothesis", "Fail to reject null hypothesis"]
    effect_size: Literal["not_computed"]


class HypothesisTestingResult(TypedDict):
    """Structured result for a successful hypothesis test.

    ``test_info`` is a discriminated union keyed by ``test_type`` (t-test,
    chi-square, correlation, ANOVA, ...); each variant has its own field set
    and value types, so it is left as ``dict[str, Any]`` rather than forcing
    a false shared shape.
    """

    success: Literal[True]
    file_path: str
    test_info: dict[str, Any]
    results: HypothesisTestInterpretation
    message: str


class MissingDataInfo(TypedDict):
    """Missing-value counts, plus row-level missing-data coverage."""

    total_missing: int
    missing_by_column: dict[str, int]
    missing_percentage: dict[str, float]
    rows_with_missing: int
    complete_rows: int


class ImputationColumnInfo(TypedDict):
    """Per-column imputation method and outcome."""

    method: str
    fill_value: float | str
    imputed_count: int


class HandleMissingDataResult(TypedDict):
    """Structured result for a successful missing-data handling call.

    Field presence depends on ``strategy``: ``detect`` returns only
    ``original_shape``/``missing_data_info``; ``remove`` and ``impute`` also
    write an output file and add their own strategy-specific fields.
    """

    success: Literal[True]
    file_path: str
    original_shape: tuple[int, int]
    missing_data_info: MissingDataInfo
    message: str
    output_file: NotRequired[str]
    new_shape: NotRequired[tuple[int, int]]
    removed_rows: NotRequired[int]
    imputation_method: NotRequired[str]
    imputation_info: NotRequired[dict[str, ImputationColumnInfo]]


class OutlierColumnInfo(TypedDict):
    """IQR-based outlier statistics for one numeric column."""

    outlier_count: int
    outlier_percentage: float
    lower_bound: float
    upper_bound: float
    outlier_values: list[float]


class CleaningResults(TypedDict):
    """Nested cleaning statistics for a successful clean_data call."""

    original_shape: tuple[int, int]
    original_memory_mb: float
    final_shape: tuple[int, int]
    final_memory_mb: float
    memory_reduction_mb: float
    outliers_info: dict[str, OutlierColumnInfo] | None
    type_changes: dict[str, str] | None
    duplicates_removed: NotRequired[int]


class CleanDataResult(TypedDict):
    """Structured result for a successful data cleaning call."""

    success: Literal[True]
    file_path: str
    output_file: str
    cleaning_results: CleaningResults
    message: str


class MergeStats(TypedDict):
    """Row/column shape and join-key coverage for a dataset merge."""

    left_shape: tuple[int, int]
    right_shape: tuple[int, int]
    merged_shape: tuple[int, int]
    join_type: str
    left_on: str
    right_on: str
    common_values: int
    left_only_values: int
    right_only_values: int


class MergeDatasetsResult(TypedDict):
    """Structured result for a successful dataset merge.

    C1 lean shape (#1325): the full merged dataset is on disk at ``output_file``.
    ``merged_data`` is a backward-compat alias for ``preview`` (same bounded list).
    """

    success: Literal[True]
    left_file: str
    right_file: str
    output_file: str
    rows_total: int
    rows_written: int
    columns: list[str]
    preview: list[dict[str, Any]]
    preview_truncated: bool
    merge_stats: MergeStats
    merged_data: list[dict[str, Any]]
    message: str


class PivotInfo(TypedDict):
    """Parameters and shape summary for a created pivot table."""

    index_columns: list[str]
    column_headers: list[str] | None
    value_columns: list[str] | None
    aggregation_function: str
    pivot_shape: tuple[int, int]
    original_shape: tuple[int, int]


class PivotTableResult(TypedDict):
    """Structured result for a successful pivot table creation.

    C1 lean shape (#1325): the full pivot table is on disk at ``output_file``.
    ``pivot_table`` is a backward-compat alias for ``preview`` (same bounded list).
    """

    success: Literal[True]
    file_path: str
    output_file: str
    rows_total: int
    rows_written: int
    columns: list[str]
    preview: list[dict[str, Any]]
    preview_truncated: bool
    pivot_info: PivotInfo
    pivot_table: list[dict[str, Any]]
    message: str


class TimeSeriesOperationsResult(TypedDict):
    """Structured result for a successful time-series operation.

    ``operation_info`` varies by ``operation`` (resample/rolling/lag/diff,
    each with its own field set), so it is left as ``dict[str, Any]``.

    C1 lean shape (#1325): the full result is on disk at ``output_file``.
    ``results`` is a backward-compat alias for ``preview`` (same bounded list).
    """

    success: Literal[True]
    file_path: str
    output_file: str
    rows_total: int
    rows_written: int
    columns: list[str]
    preview: list[dict[str, Any]]
    preview_truncated: bool
    operation_info: dict[str, Any]
    results: list[dict[str, Any]]
    message: str


class ValidationSummary(TypedDict):
    """Aggregate pass/fail counts across all validated columns."""

    overall_valid: bool
    total_columns_validated: int
    valid_columns: int
    invalid_columns: int
    total_violations: int


class ValidateDataResult(TypedDict):
    """Structured result for a successful data validation run.

    ``validation_results`` is keyed by column name; each entry's shape
    depends on which rules were violated (different rule types report
    different fields), so its value type is left as ``dict[str, Any]``.
    """

    success: Literal[True]
    file_path: str
    validation_summary: ValidationSummary
    validation_results: dict[str, dict[str, Any]]
    message: str


class FilterStats(TypedDict):
    """Row-count and per-filter statistics for a filter_data call."""

    original_shape: tuple[int, int]
    final_shape: tuple[int, int]
    rows_filtered: int
    filter_percentage: float
    applied_filters: list[dict[str, Any]]


class FilterDataResult(TypedDict):
    """Structured result for a successful data filtering call.

    C1 lean shape (#1325): the full filtered dataset is written to disk at
    ``output_file``; the in-context result carries only a bounded summary so
    the LLM window is never overflowed by a large result set.
    """

    success: Literal[True]
    file_path: str
    output_file: str
    rows_total: int
    rows_written: int
    columns: list[str]
    preview: list[dict[str, Any]]
    preview_truncated: bool
    filter_stats: FilterStats
    message: str


class SystemMemoryInfo(TypedDict):
    """Host system memory snapshot taken during an optimize_memory call."""

    total_gb: float
    available_gb: float
    percent_used: float


class MemoryOptimizationSummary(TypedDict):
    """Before/after memory footprint for a successful optimization."""

    initial_memory_mb: float
    final_memory_mb: float
    memory_reduction_mb: float
    memory_reduction_percentage: float
    shape: tuple[int, int]


class ColumnMemoryInfo(TypedDict):
    """Per-column memory footprint after optimization."""

    memory_mb: float
    dtype: str
    percentage_of_total: float


class OptimizationLogEntry(TypedDict):
    """One optimization pass recorded in the optimization log."""

    optimization: str
    changes: dict[str, str]


class OptimizationLog(TypedDict):
    """Log of optimization passes applied to the DataFrame."""

    initial_memory_mb: float
    initial_shape: tuple[int, int]
    optimizations_applied: list[OptimizationLogEntry]


class OptimizeMemoryResult(TypedDict):
    """Structured result for a successful memory optimization call.

    ``chunked_processing`` is only computed when ``chunk_size`` is given, and
    its helper has its own independent success/error shape, so it is left as
    ``dict[str, Any] | None`` rather than a forced single shape.
    """

    success: Literal[True]
    file_path: str
    output_file: str
    system_memory: SystemMemoryInfo
    optimization_results: MemoryOptimizationSummary
    column_memory_usage: dict[str, ColumnMemoryInfo]
    optimization_log: OptimizationLog
    chunked_processing: dict[str, Any] | None
    recommendations: list[str]
    message: str


class ProfileBasicInfo(TypedDict):
    """Shape and dtype snapshot of the profiled dataset."""

    shape: tuple[int, int]
    columns: list[str]
    dtypes: dict[str, str]
    memory_usage_mb: float


class ProfileMissingData(TypedDict):
    """Missing-value counts and affected columns for a profiled dataset."""

    total_missing: int
    missing_by_column: dict[str, int]
    missing_percentage: dict[str, float]
    columns_with_missing: list[str]
    complete_rows: int


class ProfileQualityChecks(TypedDict):
    """Structural data-quality flags found during profiling."""

    duplicate_rows: int
    constant_columns: list[str]
    high_cardinality_columns: list[str]
    mixed_type_columns: list[str]


class ProfileHighCorrelation(TypedDict):
    """One strongly correlated variable pair found during profiling."""

    variable1: str
    variable2: str
    correlation: float


class ProfileCorrelations(TypedDict):
    """Correlation matrix and notable pairs computed during profiling."""

    correlation_matrix: dict[str, dict[str, float]]
    high_correlations: list[ProfileHighCorrelation]


class ProfileSummary(TypedDict):
    """High-level counts summarizing a data profile."""

    total_columns: int
    numeric_columns: int
    categorical_columns: int
    datetime_columns: int
    total_rows: int
    complete_rows: int
    duplicate_rows: int
    memory_usage_mb: float


class ProfileDataResult(TypedDict):
    """Structured result for a successful data profiling call.

    ``column_analysis`` is keyed by column name; each entry's shape depends
    on the column's inferred type (numeric/categorical/datetime), so its
    value type is left as ``dict[str, Any]``.
    """

    success: Literal[True]
    file_path: str
    basic_info: ProfileBasicInfo
    summary: ProfileSummary
    missing_data: ProfileMissingData
    column_analysis: dict[str, dict[str, Any]]
    quality_checks: ProfileQualityChecks
    correlations: ProfileCorrelations | None
    message: str


class CsvNumericSummary(TypedDict):
    """Min/max/mean summary for one numeric CSV column."""

    count: int
    min: float
    max: float
    mean: float


class ProfileCsvResult(TypedDict):
    """Structured result for a successful profile_csv call."""

    success: Literal[True]
    file_path: str
    size_bytes: int
    columns: list[str]
    column_count: int
    row_count: int
    rows_profiled: int
    row_scan_cap: int
    scan_limited: bool
    profile_limited: bool
    dtypes: dict[str, Literal["empty", "integer", "float", "boolean", "string"]]
    null_counts: dict[str, int]
    numeric_summary: dict[str, CsvNumericSummary]
    sample_rows: list[dict[str, str]]
    message: str


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

mcp: FastMCP = FastMCP(
    "pandas",
    version="2.4.1",  # keep equal to clio-server.toml (tests/test_release_regressions.py)
    instructions=(
        "Performs data analysis operations using pandas DataFrames. "
        "Load CSV/Excel files, compute statistics, filter data, group and aggregate, "
        "and run hypothesis tests. For read-only questions start with profile_data "
        "(missing values, duplicates, outliers with row numbers) and use aggregate "
        "for grouped totals: it returns the table inline, buckets dates with "
        "'column:month' style keys, can drop duplicate rows and writes nothing. "
        "groupby_operations, pivot_table, filter_data and time_series_operations "
        "write CSV files beside the input and return only a 5-row preview; read "
        "output_file for the full result."
    ),
    middleware=[AllowedRootsMiddleware()],  # file paths stay in the allowed folders
)


# Custom exception for pandas-related errors
class PandasMCPError(Exception):
    """Custom exception for pandas MCP-related errors"""

    pass


def _checked(result: dict) -> Any:
    """Turn an implementation's ``{"success": False}`` payload into a ToolError."""
    if not result.get("success"):
        raise ToolError(result.get("error", "operation failed"))
    return result


# ========================================================================# DATA I/O TOOLS
# ========================================================================

_LOAD_DATA_ROW_CAP = 100


def _wrap_guarded_load_result(
    df: "pd.DataFrame",
    guard_result: dict[str, Any],
    *,
    total_rows: int,
    file_path: str,
    file_format: Optional[str],
) -> LoadDataResult:
    """Wrap a size-guard dict into the declared ``LoadDataResult`` shape.

    THE one wrapper for BOTH guard rounds: the declared output schema applies to
    the final result of every completed round-trip, so round 2 must return the
    same shape round 1 does — a raw guard dict fails FastMCP output validation.
    """
    guarded_records = json_safe_records(list(guard_result.get("records", [])))
    info = {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "memory_usage": int(df.memory_usage(deep=True).sum()),
        "missing_values": {k: int(v) for k, v in df.isnull().sum().to_dict().items()},
    }
    return cast(
        LoadDataResult,
        {
            "success": True,
            "file_path": file_path,
            "file_format": file_format or _detect_format(file_path),
            "data": guarded_records,
            "total_rows": total_rows,
            "info": info,
            "size_guard": {k: v for k, v in guard_result.items() if k != "records"},
            "message": (
                f"Successfully loaded {len(guarded_records)} of "
                f"{total_rows} rows from {file_path}"
            ),
        },
    )


@mcp.tool(
    name="load_data",
    title="Load Data",
    description=(
        "Load and parse data from CSV, Excel, JSON, Parquet, or HDF5 files with "
        "optional column selection and row limiting. For large files, clio-aware "
        "clients are asked to narrow the result via the MRTR size-guard (#1325)."
    ),
    annotations={
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
    },
    tags={"data-analysis", "io"},
)
async def load_data_tool(
    ctx: Context,
    file_path: Annotated[str, Field(description="Absolute path to the data file")],
    file_format: Annotated[
        Optional[str],
        Field(
            description="File format (csv, excel, json, parquet; HDF5 is read by the hdf5 server); auto-detected if omitted"
        ),
    ] = None,
    sheet_name: Annotated[
        Optional[str], Field(description="Excel sheet name or index")
    ] = None,
    encoding: Annotated[
        Optional[str],
        Field(
            description="Character encoding (e.g. utf-8, latin-1); auto-detected if omitted"
        ),
    ] = None,
    columns: Annotated[
        Optional[List[str]],
        Field(description="Specific columns to load; None loads all"),
    ] = None,
    nrows: Annotated[
        Optional[int], Field(description="Maximum rows to load; None loads all")
    ] = None,
    max_tokens: Annotated[
        Optional[int],
        Field(
            description=(
                "Token budget for the returned data block. Defaults to 8 000 tokens "
                "(≈ 32 000 chars). When the result exceeds this budget and the client "
                "advertises the agent-driven-elicitation extension, the tool asks the "
                "agent to narrow the result via the MRTR guard (#1325)."
            )
        ),
    ] = None,
) -> LoadDataResult:
    """Load data from various file formats with comprehensive parsing options.

    When the loaded data exceeds the token budget and the connected client
    advertises ``x-clio-agent/agent-driven-elicitation``, this tool returns an
    ``InputRequiredResult`` asking the agent to narrow the result (MRTR,
    SEP-2322).  On re-invocation the agent's narrowing is applied and only the
    bounded result is returned.  Generic/non-clio clients always receive the
    full data (never an ``InputRequiredResult``).
    """
    from .implementation.size_guard import DEFAULT_MAX_TOKENS

    effective_max_tokens = max_tokens if max_tokens is not None else DEFAULT_MAX_TOKENS

    try:
        logger.info(f"Loading data from: {file_path}")

        # Round 2: agent has answered the size-guard narrowing question.
        # Re-load the full DataFrame and delegate to the guard for narrowing.
        if ctx.input_responses is not None:
            import json as _json

            state_token = ctx.request_state
            try:
                state = _json.loads(state_token) if state_token else {}
            except (ValueError, TypeError):
                state = {}
            fp = state.get("file_path", file_path)
            fmt = state.get("file_format", file_format)
            sn = state.get("sheet_name", sheet_name)
            enc = state.get("encoding", encoding)
            cols = state.get("columns", columns)
            toks = int(state.get("max_tokens", effective_max_tokens))
            df = _load_full_df(fp, fmt, sn, enc, cols)
            round2_records = df.to_dict("records")
            guard_result = await guard_records_payload(
                ctx=ctx,
                full_df=df,
                records=round2_records,
                max_tokens=toks,
            )
            # Defensive: a re-elicitation (another InputRequiredResult) is
            # protocol-legal and passes through as-is.
            if isinstance(guard_result, mcp_types.InputRequiredResult):
                return guard_result  # type: ignore[return-value]
            return _wrap_guarded_load_result(
                df,
                guard_result,
                total_rows=len(round2_records),
                file_path=fp,
                file_format=fmt,
            )

        # Round 1: load the full DataFrame and run the guard.
        df = _load_full_df(file_path, file_format, sheet_name, encoding, columns)
        if nrows is not None:
            df = df.head(nrows)
        records = df.to_dict("records")

        # Inline guard call — may return a plain dict (within budget or extension
        # absent) or an InputRequiredResult (over budget + extension present).
        import json as _json

        guard_result = await guard_records_payload(
            ctx=ctx,
            full_df=df,
            records=records,
            max_tokens=effective_max_tokens,
        )

        # If guard returned an InputRequiredResult we stamp the state_hint so
        # round 2 knows how to reload the file (guard builds request_state from
        # its own estimate; we override it with the richer token here).
        if isinstance(guard_result, mcp_types.InputRequiredResult):
            # Merge our file-reload hint into the guard's state token.
            try:
                guard_state = _json.loads(guard_result.request_state or "{}")
            except (ValueError, TypeError):
                guard_state = {}
            guard_state.update(
                {
                    "file_path": file_path,
                    "file_format": file_format,
                    "sheet_name": sheet_name,
                    "encoding": encoding,
                    "columns": columns,
                }
            )
            return mcp_types.InputRequiredResult(
                input_requests=guard_result.input_requests,
                request_state=_json.dumps(guard_state),
            )

        # Within budget or extension absent: return the standard LoadDataResult
        # shape, embedding the guard block for observability.
        if "records" not in guard_result:
            guard_result = {**guard_result, "records": records}
        if guard_result.get("action") == "extension_absent_full_returned":
            # Clients that cannot narrow keep load_data's historical 100-row cap.
            guard_result = {
                **guard_result,
                "action": "extension_absent_capped",
                "note": (
                    f"Result exceeds the {effective_max_tokens}-token budget and the "
                    "client cannot narrow it; returning the first "
                    f"{_LOAD_DATA_ROW_CAP} rows."
                ),
                "records": guard_result["records"][:_LOAD_DATA_ROW_CAP],
            }
        return _wrap_guarded_load_result(
            df,
            guard_result,
            total_rows=len(records),
            file_path=file_path,
            file_format=file_format,
        )

    except ToolError:
        raise
    except Exception as e:
        logger.error(f"Data loading error: {e}")
        raise ToolError(f"Data loading error: {e}") from e


def _load_full_df(
    file_path: str,
    file_format: Optional[str],
    sheet_name: Optional[str],
    encoding: Optional[str],
    columns: Optional[List[str]],
) -> Any:
    """Load the full DataFrame from file (no row cap).  Raises on error."""
    import pandas as _pd

    if file_format is None:
        ext = os.path.splitext(file_path)[1].lower()
        file_format = {
            ".csv": "csv",
            ".xlsx": "excel",
            ".xls": "excel",
            ".json": "json",
            ".parquet": "parquet",
            ".h5": "hdf5",
            ".hdf5": "hdf5",
        }.get(ext, "csv")

    if file_format == "csv":
        return _pd.read_csv(file_path, encoding=encoding, usecols=columns)
    if file_format == "excel":
        df = _pd.read_excel(file_path, sheet_name=sheet_name, usecols=columns)
        if isinstance(df, dict):
            df = list(df.values())[0]
        return df
    if file_format == "json":
        df = _pd.read_json(file_path, encoding=encoding)
        return df[columns] if columns else df
    if file_format == "parquet":
        return _pd.read_parquet(file_path, columns=columns)
    if file_format == "hdf5":
        # read_hdf goes through PyTables, which unpickles data from the file.
        raise ValueError(
            "HDF5 files are not loaded by the pandas server: pandas' read_hdf "
            "can run code stored in the file. Read HDF5 with the hdf5 server."
        )
    raise ValueError(f"Unsupported file format: {file_format}")


def _detect_format(file_path: str) -> str:
    """Auto-detect file format from extension."""
    ext = os.path.splitext(file_path)[1].lower()
    return {
        ".csv": "csv",
        ".xlsx": "excel",
        ".xls": "excel",
        ".json": "json",
        ".parquet": "parquet",
        ".h5": "hdf5",
        ".hdf5": "hdf5",
    }.get(ext, "csv")


@mcp.tool(
    name="save_data",
    title="Save Data",
    description="Save data to CSV, Excel, JSON, Parquet, or HDF5 with auto-detected format and optional index inclusion.",
    annotations={
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": True,
    },
    tags={"data-analysis", "io"},
)
async def save_data_tool(
    data: Annotated[
        dict, Field(description="Data dictionary to save (structured data format)")
    ],
    file_path: Annotated[
        str, Field(description="Absolute path where the file will be saved")
    ],
    file_format: Annotated[
        Optional[str],
        Field(
            description="Output format (csv, excel, json, parquet, hdf5); auto-detected if omitted"
        ),
    ] = None,
    index: Annotated[
        bool, Field(description="Whether to include row indices in output")
    ] = True,
) -> SaveDataResult:
    """Save data to various file formats with comprehensive export options."""
    try:
        logger.info(f"Saving data to: {file_path}")
        return _checked(save_data_file(data, file_path, file_format, index))
    except Exception as e:
        logger.error(f"Data saving error: {e}")
        raise ToolError(f"Data saving error: {e}") from e


# ========================================================================# STATISTICAL ANALYSIS TOOLS
# ========================================================================

@mcp.tool(
    name="statistical_summary",
    title="Statistical Summary",
    description="Compute descriptive statistics, distribution analysis, and outlier detection for numerical and categorical columns.",
    annotations={
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
    },
    tags={"data-analysis", "statistics"},
)
async def statistical_summary_tool(
    file_path: Annotated[str, Field(description="Absolute path to the data file")],
    columns: Annotated[
        Optional[List[str]],
        Field(description="Columns to analyze; None analyzes all numerical columns"),
    ] = None,
    include_distributions: Annotated[
        bool, Field(description="Include distribution analysis and normality tests")
    ] = False,
) -> StatisticalSummaryResult:
    """Generate comprehensive statistical summary with advanced analytics."""
    try:
        logger.info(f"Generating statistical summary for: {file_path}")
        return _checked(
            get_statistical_summary(file_path, columns, include_distributions)
        )
    except Exception as e:
        logger.error(f"Statistical analysis error: {e}")
        raise ToolError(f"Statistical analysis error: {e}") from e


@mcp.tool(
    name="correlation_analysis",
    title="Correlation Analysis",
    description="Compute correlation matrices (Pearson, Spearman, or Kendall) with significance testing and strong-correlation detection.",
    annotations={
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
    },
    tags={"data-analysis", "statistics"},
)
async def correlation_analysis_tool(
    file_path: Annotated[str, Field(description="Absolute path to the data file")],
    method: Annotated[
        str, Field(description="Correlation method: pearson, spearman, or kendall")
    ] = "pearson",
    columns: Annotated[
        Optional[List[str]],
        Field(description="Columns to analyze; None analyzes all numerical columns"),
    ] = None,
) -> CorrelationAnalysisResult:
    """Perform comprehensive correlation analysis with statistical significance testing."""
    try:
        logger.info(f"Performing correlation analysis on: {file_path}")
        return _checked(get_correlation_analysis(file_path, method, columns))
    except Exception as e:
        logger.error(f"Correlation analysis error: {e}")
        raise ToolError(f"Correlation analysis error: {e}") from e


@mcp.tool(
    name="hypothesis_testing",
    title="Hypothesis Test",
    description="Run statistical hypothesis tests (t-test, chi-square, ANOVA, normality, Mann-Whitney) with test statistics and p-values; effect sizes are not computed.",
    annotations={
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
    },
    tags={"data-analysis", "statistics"},
)
async def hypothesis_testing_tool(
    file_path: Annotated[str, Field(description="Absolute path to the data file")],
    test_type: Annotated[
        str,
        Field(
            description="Test type: t_test, chi_square, anova, normality, mann_whitney, correlation"
        ),
    ],
    column1: Annotated[str, Field(description="Primary column for testing")],
    column2: Annotated[
        Optional[str],
        Field(
            description="Secondary column for two-sample tests; None for single-sample"
        ),
    ] = None,
    alpha: Annotated[
        float, Field(description="Significance level (e.g. 0.05, 0.01)")
    ] = 0.05,
) -> HypothesisTestingResult:
    """Perform a hypothesis test and report its statistic and p-value."""
    try:
        logger.info(f"Performing hypothesis testing on: {file_path}")
        result = hypothesis_testing(file_path, test_type, column1, column2, alpha)
        if not result.get("success"):
            raise ToolError(result.get("error", "Hypothesis test failed"))
        return cast(HypothesisTestingResult, result)
    except Exception as e:
        logger.error(f"Hypothesis testing error: {e}")
        raise ToolError(f"Hypothesis testing error: {e}") from e


# ========================================================================# DATA CLEANING TOOLS
# ========================================================================

@mcp.tool(
    name="handle_missing_data",
    title="Fix Missing Data",
    description="Detect, impute, or remove missing values using strategies like mean/median/mode fill, forward/backward fill, or interpolation.",
    annotations={
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": True,
    },
    tags={"data-analysis", "cleaning"},
)
async def handle_missing_data_tool(
    file_path: Annotated[str, Field(description="Absolute path to the data file")],
    strategy: Annotated[
        str, Field(description="Strategy: detect, impute, or remove")
    ] = "detect",
    method: Annotated[
        Optional[str],
        Field(
            description="Imputation method: mean, median, mode, forward_fill, backward_fill, interpolate. Interpolate fills interior numeric gaps linearly by row position; endpoints and non-numeric gaps remain missing."
        ),
    ] = None,
    columns: Annotated[
        Optional[List[str]], Field(description="Columns to process; None processes all")
    ] = None,
) -> HandleMissingDataResult:
    """Handle missing data with comprehensive strategies and statistical methods."""
    try:
        logger.info(f"Handling missing data in: {file_path}")
        result = handle_missing_data(file_path, strategy, method, columns)
        if not result["success"]:
            raise ToolError(result["error"])
        return cast(HandleMissingDataResult, result)
    except Exception as e:
        logger.error(f"Missing data handling error: {e}")
        raise ToolError(f"Missing data handling error: {e}") from e


@mcp.tool(
    name="clean_data",
    title="Clean Data",
    description="Remove duplicates, detect outliers via IQR/Z-score, and optimize data types in a single pass. Writes <input>_cleaned.csv beside the input, overwriting any previous one.",
    annotations={
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": True,
    },
    tags={"data-analysis", "cleaning"},
)
async def clean_data_tool(
    file_path: Annotated[str, Field(description="Absolute path to the data file")],
    remove_duplicates: Annotated[
        bool, Field(description="Identify and remove duplicate records")
    ] = False,
    detect_outliers: Annotated[
        bool, Field(description="Detect outliers using IQR and Z-score")
    ] = False,
    convert_types: Annotated[
        bool, Field(description="Automatically optimize data types")
    ] = False,
) -> CleanDataResult:
    """Perform comprehensive data cleaning with advanced quality improvement techniques."""
    try:
        logger.info(f"Cleaning data in: {file_path}")
        return _checked(
            clean_data(file_path, remove_duplicates, detect_outliers, convert_types)
        )
    except Exception as e:
        logger.error(f"Data cleaning error: {e}")
        raise ToolError(f"Data cleaning error: {e}") from e


# ========================================================================# DATA TRANSFORMATION TOOLS
# ========================================================================

@mcp.tool(
    name="groupby_operations",
    title="Group Data",
    description="Group data by columns and apply aggregations with optional pre-filter. Writes output_file or <input>_grouped.csv. Existing output is refused unless overwrite=true; the input cannot be replaced. Use aggregate for a read-only inline result.",
    annotations={
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": False,
    },
    tags={"data-analysis", "transformation"},
)
async def groupby_operations_tool(
    file_path: Annotated[str, Field(description="Absolute path to the data file")],
    group_by: Annotated[List[str], Field(description="Columns to group by")],
    operations: Annotated[
        Dict[str, str],
        Field(
            description="Column:operation pairs, e.g. {'salary': 'mean', 'age': 'sum'}"
        ),
    ],
    filter_condition: Annotated[
        Optional[str],
        Field(description="Optional row filter, e.g. 'age > 30'; no @ names or calls"),
    ] = None,
    output_file: Annotated[
        Optional[str],
        Field(description="Output CSV path; defaults to <input>_grouped.csv"),
    ] = None,
    overwrite: Annotated[
        bool, Field(description="Explicitly allow replacing an existing output file")
    ] = False,
) -> GroupByOperationsResult:
    """Perform sophisticated groupby operations with comprehensive aggregation options."""
    try:
        logger.info(f"Performing groupby operations on: {file_path}")
        return _checked(
            groupby_operations(
                file_path,
                group_by,
                operations,
                filter_condition,
                output_file,
                overwrite,
            )
        )
    except Exception as e:
        logger.error(f"Groupby operations error: {e}")
        raise ToolError(f"Groupby operations error: {e}") from e


class AggregateResult(TypedDict):
    """Structured result for a read-only grouped aggregation."""

    success: Literal[True]
    file_path: str
    group_by: list[str]
    columns: list[str]
    rows_read: int
    duplicates_dropped: int
    rows_filtered_out: int
    rows_aggregated: int
    number_of_groups: int
    truncated: bool
    results: list[dict[str, Any]]
    message: str
    notes: NotRequired[list[str]]


@mcp.tool(
    name="aggregate",
    title="Aggregate Data",
    description=(
        "Read-only grouped aggregation returned inline; writes no file. Group keys "
        "are columns or 'column:period' (year, quarter, month, week, day, hour) for "
        "date buckets. Optional duplicate-row removal and pandas query filter, "
        "several operations per column, sorting, at most max_groups rows."
    ),
    annotations={
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
    },
    tags={"data-analysis", "aggregation"},
)
async def aggregate_tool(
    file_path: Annotated[str, Field(description="Path to the CSV file")],
    group_by: Annotated[
        List[str],
        Field(
            description="Group keys, e.g. ['region', 'date:month']; missing keys form their own group"
        ),
    ],
    operations: Annotated[
        Dict[str, str],
        Field(
            description="Column to operation or comma-separated operations, e.g. {'revenue': 'sum,mean'}. Operations: sum, mean, median, min, max, count, std, var, nunique, first, last. Output columns are <column>_<operation> plus rows."
        ),
    ],
    filter_condition: Annotated[
        Optional[str],
        Field(
            description="Optional row filter applied after duplicate removal, e.g. 'revenue < 50000 and units > 0'. Supports column names (backticks for names with spaces), constants, comparisons, in/not in, and/or/not and arithmetic on columns; no @ references or function calls"
        ),
    ] = None,
    drop_duplicates: Annotated[
        bool, Field(description="Drop fully duplicated rows before filtering")
    ] = False,
    sort_by: Annotated[
        Optional[str],
        Field(description="Output column to sort by; default sorts by group keys"),
    ] = None,
    descending: Annotated[bool, Field(description="Sort descending")] = False,
    max_groups: Annotated[
        int, Field(description="Most result rows to return (1 to 10000)")
    ] = 1000,
) -> AggregateResult:
    """Group and aggregate a CSV without writing any file."""
    try:
        return _checked(
            aggregate(
                file_path,
                group_by,
                operations,
                filter_condition,
                drop_duplicates,
                sort_by,
                descending,
                max_groups,
            )
        )
    except ToolError:
        raise
    except Exception as e:
        raise ToolError(f"Aggregation error: {e}") from e


@mcp.tool(
    name="merge_datasets",
    title="Merge Datasets",
    description="Join two datasets using inner, outer, left, or right joins on specified key columns. Writes <left_file>_merged.csv beside the left file, overwriting any previous one.",
    annotations={
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": True,
    },
    tags={"data-analysis", "transformation"},
)
async def merge_datasets_tool(
    left_file: Annotated[str, Field(description="Absolute path to the left dataset")],
    right_file: Annotated[str, Field(description="Absolute path to the right dataset")],
    join_type: Annotated[
        str, Field(description="Join type: inner, outer, left, or right")
    ] = "inner",
    left_on: Annotated[
        Optional[str], Field(description="Join column in left dataset")
    ] = None,
    right_on: Annotated[
        Optional[str], Field(description="Join column in right dataset")
    ] = None,
    on: Annotated[
        Optional[str], Field(description="Common join column (if same name in both)")
    ] = None,
) -> MergeDatasetsResult:
    """Merge and join datasets with comprehensive integration capabilities."""
    try:
        logger.info(f"Merging datasets: {left_file} and {right_file}")
        return _checked(
            merge_datasets(left_file, right_file, join_type, left_on, right_on, on)
        )
    except Exception as e:
        logger.error(f"Dataset merge error: {e}")
        raise ToolError(f"Dataset merge error: {e}") from e


@mcp.tool(
    name="pivot_table",
    title="Pivot Table",
    description="Create pivot tables with configurable row index, column headers, value columns, and aggregation function. Writes <input>_pivot.csv beside the input, overwriting any previous one.",
    annotations={
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": True,
    },
    tags={"data-analysis", "transformation"},
)
async def pivot_table_tool(
    file_path: Annotated[str, Field(description="Absolute path to the data file")],
    index: Annotated[List[str], Field(description="Columns to use as row index")],
    columns: Annotated[
        Optional[List[str]], Field(description="Columns to use as column headers")
    ] = None,
    values: Annotated[
        Optional[List[str]],
        Field(description="Columns to aggregate; None uses all numerical"),
    ] = None,
    aggfunc: Annotated[
        str,
        Field(description="Aggregation function: mean, sum, count, min, max, std, var"),
    ] = "mean",
) -> PivotTableResult:
    """Create sophisticated pivot tables with comprehensive aggregation options."""
    try:
        logger.info(f"Creating pivot table for: {file_path}")
        return _checked(create_pivot_table(file_path, index, columns, values, aggfunc))
    except Exception as e:
        logger.error(f"Pivot table error: {e}")
        raise ToolError(f"Pivot table error: {e}") from e


# ========================================================================# TIME SERIES TOOLS
# ========================================================================

@mcp.tool(
    name="time_series_operations",
    title="Transform Series",
    description="Resample, compute rolling statistics, create lag features, or difference a time series. Writes <input>_<operation>.csv beside the input, overwriting any previous one.",
    annotations={
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": True,
    },
    tags={"data-analysis", "time-series"},
)
async def time_series_operations_tool(
    file_path: Annotated[str, Field(description="Absolute path to the data file")],
    date_column: Annotated[str, Field(description="Column containing datetime values")],
    operation: Annotated[
        str,
        Field(description="Operation: resample, rolling, lag, or diff"),
    ],
    window_size: Annotated[
        Optional[int], Field(description="Window size for rolling/lag operations")
    ] = None,
    frequency: Annotated[
        Optional[str], Field(description="Resampling frequency: D, W, M, Q, Y")
    ] = None,
) -> TimeSeriesOperationsResult:
    """Perform comprehensive time series operations with advanced temporal analysis."""
    try:
        logger.info(f"Performing time series operations on: {file_path}")
        return _checked(
            time_series_operations(
                file_path, date_column, operation, window_size, frequency
            )
        )
    except Exception as e:
        logger.error(f"Time series operations error: {e}")
        raise ToolError(f"Time series operations error: {e}") from e


# ========================================================================# DATA VALIDATION TOOLS
# ========================================================================

@mcp.tool(
    name="validate_data",
    title="Validate Data",
    description="Validate columns against rules for min/max range, data type, nullability, uniqueness, and regex patterns. Each violation lists up to 10 offending rows (0-based data row and value), worst first.",
    annotations={
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
    },
    tags={"data-analysis", "validation"},
)
async def validate_data_tool(
    file_path: Annotated[str, Field(description="Absolute path to the data file")],
    validation_rules: Annotated[
        Dict[str, Dict[str, Any]],
        Field(
            description="Validation rules: {column: {rule_type: value}}. Rules: min_value, max_value, dtype, allow_null, unique, pattern"
        ),
    ],
) -> ValidateDataResult:
    """Perform comprehensive data validation with advanced constraint checking."""
    try:
        logger.info(f"Validating data in: {file_path}")
        return _checked(validate_data(file_path, validation_rules))
    except Exception as e:
        logger.error(f"Data validation error: {e}")
        raise ToolError(f"Data validation error: {e}") from e


# ========================================================================# DATA FILTERING TOOLS
# ========================================================================

@mcp.tool(
    name="filter_data",
    title="Filter Data",
    description="Filter rows using comparison, membership, pattern-matching, and null-check operators across multiple columns. Writes <input>_filtered.csv beside the input (or output_file), overwriting any previous one.",
    annotations={
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": True,
    },
    tags={"data-analysis", "filtering"},
)
async def filter_data_tool(
    file_path: Annotated[str, Field(description="Absolute path to the data file")],
    filter_conditions: Annotated[
        Dict[str, Any],
        Field(
            description="Filter conditions: {column: {operator: value}}, e.g. {'machine': {'eq': 'gamma'}}. Each column accepts one operator; columns are combined with AND. Also accepts scalar equality or {'operator': 'eq', 'value': 'gamma'}. Operators: eq, ne, gt, lt, ge, le, in, not_in, contains, regex, startswith, endswith, between, isnull, notnull."
        ),
    ],
    output_file: Annotated[
        Optional[str],
        Field(
            description="Path to save filtered data; None writes beside the input with a _filtered.csv suffix"
        ),
    ] = None,
) -> FilterDataResult:
    """Perform advanced data filtering with boolean indexing and conditional expressions.

    C1 lean return (#1325): the FULL filtered result is written to ``output_file``
    on disk. The in-context result is a lean summary (rows_total, rows_written,
    columns, and a bounded preview of at most 5 rows) -- never the full dataset.
    Downstream skills read the cleaned CSV by path from ``output_file``.
    """
    logger.info(f"Filtering data in: {file_path}")
    result = filter_data(file_path, filter_conditions, output_file)
    if not result.get("success"):
        raise ToolError(result.get("error", "Data filtering failed"))
    return cast(FilterDataResult, result)


# ========================================================================# MEMORY OPTIMIZATION TOOLS
# ========================================================================

@mcp.tool(
    name="optimize_memory",
    title="Optimize Memory",
    description="Analyze and reduce DataFrame memory usage through automatic dtype optimization and chunked-processing recommendations. Writes <input>_optimized.csv beside the input, overwriting any previous one.",
    annotations={
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": True,
    },
    tags={"data-analysis", "optimization"},
)
async def optimize_memory_tool(
    file_path: Annotated[str, Field(description="Absolute path to the data file")],
    optimize_dtypes: Annotated[
        bool,
        Field(description="Automatically optimize data types for memory efficiency"),
    ] = True,
    chunk_size: Annotated[
        Optional[int],
        Field(description="Chunk size for processing large files; None for automatic"),
    ] = None,
) -> OptimizeMemoryResult:
    """Perform advanced memory optimization for large datasets."""
    try:
        logger.info(f"Optimizing memory usage for: {file_path}")
        return _checked(optimize_memory_usage(file_path, optimize_dtypes, chunk_size))
    except Exception as e:
        logger.error(f"Memory optimization error: {e}")
        raise ToolError(f"Memory optimization error: {e}") from e


# ========================================================================# DATA PROFILING TOOLS
# ========================================================================

@mcp.tool(
    name="profile_data",
    title="Profile Data",
    description="Generate a full dataset profile: shape, types, missing values, distributions, quality checks, and optional correlations. Numeric columns include IQR outlier counts and the 5 rows furthest from the median.",
    annotations={
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
    },
    tags={"data-analysis", "profiling"},
)
async def profile_data_tool(
    file_path: Annotated[str, Field(description="Absolute path to the data file")],
    include_correlations: Annotated[
        bool, Field(description="Include correlation analysis between variables")
    ] = False,
    sample_size: Annotated[
        Optional[int],
        Field(description="Rows to sample for large datasets; None uses full dataset"),
    ] = None,
) -> ProfileDataResult:
    """Perform comprehensive data profiling with statistical analysis and quality assessment."""
    try:
        logger.info(f"Profiling data in: {file_path}")
        return _checked(profile_data(file_path, include_correlations, sample_size))
    except Exception as e:
        logger.error(f"Data profiling error: {e}")
        raise ToolError(f"Data profiling error: {e}") from e


@mcp.tool(
    name="profile_csv",
    title="Profile CSV",
    description="Quickly profile a CSV file: row/column counts, per-column dtype, null counts, and min/max/mean for numeric columns.",
    annotations={
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
    },
    tags={"data-analysis", "profiling", "csv"},
)
async def profile_csv_tool(
    data_path: Annotated[str, Field(description="Absolute path to the CSV file")],
    columns: Annotated[
        Optional[List[str]],
        Field(description="Subset of columns to profile; None profiles all"),
    ] = None,
    max_rows: Annotated[
        Optional[int],
        Field(
            description="Maximum rows to retain for statistics (default 5000, capped at 250000)"
        ),
    ] = None,
) -> ProfileCsvResult:
    """Generate a fast, dependency-light profile of a CSV file."""
    try:
        logger.info(f"Profiling CSV file: {data_path}")
        result = profile_csv(data_path, columns, max_rows)
        if not result.get("success", False):
            raise ToolError(
                f"CSV profiling error: {result.get('error', 'unknown error')}"
            )
        return cast(ProfileCsvResult, result)
    except ToolError:
        raise
    except Exception as e:
        logger.error(f"CSV profiling error: {e}")
        raise ToolError(f"CSV profiling error: {e}") from e


# ========================================================================# RESOURCES
# ========================================================================

@mcp.resource("pandas://capabilities")
def pandas_capabilities() -> dict:
    """Supported pandas operations and file formats."""
    return {
        "file_formats": ["csv", "excel", "parquet", "json"],
        "operations": [
            "statistics",
            "filtering",
            "groupby",
            "aggregation",
            "hypothesis testing",
        ],
    }


# ========================================================================# PROMPTS
# ========================================================================

@mcp.prompt()
def analyze_dataset(file_path: str) -> list[Message]:
    """Guided workflow for exploring and analyzing a dataset."""
    return [
        Message(
            f"I need to analyze the dataset at {file_path}. "
            "Load it, show basic statistics, identify interesting patterns, "
            "and suggest further analysis."
        ),
    ]


def main() -> None:
    """Main entry point for the Pandas MCP server."""
    import argparse

    parser = argparse.ArgumentParser(description="Pandas MCP Server")
    parser.add_argument("--transport", choices=["stdio", "http"], default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    transport = args.transport or os.getenv("MCP_TRANSPORT", "stdio")
    if transport == "http":
        mcp.run(transport="http", host=args.host, port=args.port)
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
