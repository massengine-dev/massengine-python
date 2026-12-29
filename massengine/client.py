"""Zero-dependency Python HTTP/JSON client for MassEngine."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import ssl
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union
import urllib.error
import urllib.parse
import urllib.request

SDK_VERSION = "2.0.0"
USER_AGENT = f"massengine-python/{SDK_VERSION}"
DEFAULT_MAX_RESPONSE_BYTES = 64 * 1024 * 1024  # 64 MiB
MAX_ERROR_RESPONSE_BYTES = 65536               # 64 KiB
_MAX_LINE_READ_CHUNK = 4 * 1024 * 1024
_MAX_STREAM_LINE_BYTES = 16 * 1024 * 1024      # 16 MiB
_MAX_SPARSE_TERMS = 65536
_MAX_VECTOR_DIM = 65536
_MAX_DOC_ID = (1 << 43) - 2
_MAX_COORD_ABS = 1e15
_MAX_BATCH_SEARCH_SIZE = 4096
_MAX_BATCH_GET_SIZE = 1000
_VALID_PRECISIONS = ("turbo", "balanced", "high", "exact")
_VALID_METRICS = ("cosine", "dot", "inner_product", "ip", "l2", "euclidean")


class MassEngineError(Exception):
    """Raised when the MassEngine gateway returns a non-2xx HTTP status."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(f"massengine api (status {status_code}): {message}")
        self.status_code = status_code
        self.message = message


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Prevents urllib from following HTTP redirects and leaking Authorization headers."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        return None


def _validate_segment(segment: str) -> str:
    if not isinstance(segment, str) or segment in ("", ".", ".."):
        raise ValueError("invalid URL path segment")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in segment):
        raise ValueError("invalid control character in URL path segment")
    return urllib.parse.quote(segment, safe="")


def _validate_identifier(value: str, label: str) -> str:
    if not isinstance(value, str) or "/" in value or "\\" in value:
        raise ValueError(f"invalid {label} identifier")
    return _validate_segment(value)


def _escape_doc_id(doc_id: str) -> str:
    if not isinstance(doc_id, str) or doc_id == "":
        raise ValueError("document identifier must be a non-empty string")
    if doc_id == "batch-get":
        raise ValueError("reserved document identifier")
    parts = doc_id.split("/")
    return "/".join(_validate_segment(part) for part in parts)


def _validate_finite_float_seq(vector: Any, label: str = "vector") -> List[float]:
    if vector is None or isinstance(vector, (str, bytes, bytearray)):
        raise ValueError(f"{label} must be a sequence of finite numbers")
    try:
        raw = list(vector)
    except TypeError:
        raise ValueError(f"{label} must be a sequence of finite numbers") from None
    out: List[float] = []
    for v in raw:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or abs(float(v)) > _MAX_COORD_ABS:
            raise ValueError(f"{label} must contain only finite numbers within bounds")
        out.append(float(v))
    return out


def _validate_vector(vector: Any) -> List[float]:
    vals = _validate_finite_float_seq(vector, "vector")
    if len(vals) == 0:
        raise ValueError("vector must be a non-empty sequence of numbers")
    return vals


def _validate_optional_vector(vector: Any) -> List[float]:
    if vector is None:
        return []
    return _validate_finite_float_seq(vector, "vector")


def _validate_sparse(
    sparse_indices: Any,
    sparse_values: Any,
) -> Optional[Tuple[List[int], List[float]]]:
    if sparse_indices is None and sparse_values is None:
        return None
    if sparse_indices is None or sparse_values is None:
        raise ValueError("sparse_indices and sparse_values must both be provided with equal length")
    if isinstance(sparse_indices, (str, bytes, bytearray)):
        raise ValueError("sparse_indices must be a sequence of uint32 integers")
    try:
        raw_idx = list(sparse_indices)
    except TypeError:
        raise ValueError("sparse_indices must be a sequence of uint32 integers") from None
    vals = _validate_finite_float_seq(sparse_values, "sparse_values")
    if len(raw_idx) != len(vals):
        raise ValueError("sparse_indices and sparse_values must have equal length")
    if len(raw_idx) > _MAX_SPARSE_TERMS:
        raise ValueError(f"sparse vector exceeds maximum of {_MAX_SPARSE_TERMS} terms")
    if len(raw_idx) == 0:
        return None
    idx_out: List[int] = []
    for idx in raw_idx:
        if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0 or idx > 0xFFFFFFFF:
            raise ValueError("sparse_indices must contain integers in [0, 4294967295]")
        idx_out.append(idx)
    return idx_out, vals


def _validate_hybrid_alpha(alpha: Any) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(float(alpha)):
        raise ValueError("hybrid_alpha must be a finite number between 0.0 and 1.0")
    val = float(alpha)
    if val < 0.0 or val > 1.0:
        raise ValueError("hybrid_alpha must be between 0.0 and 1.0")
    return val


def _validate_min_score(val: Any) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ValueError("min_score must be a finite number")
    return float(val)


def _extract_error_message(raw_text: str) -> str:
    msg = raw_text.strip()
    try:
        parsed = json.loads(raw_text)
        if isinstance(parsed, dict) and parsed.get("error"):
            msg = str(parsed["error"])
    except Exception:
        pass
    return msg


def _check_int(val: Any, label: str, lo: int, hi: Optional[int] = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < lo or (hi is not None and val > hi):
        bound_desc = f"[{lo}, {hi}]" if hi is not None else f">= {lo}"
        raise ValueError(f"{label} must be an integer in {bound_desc}")
    return val


def _check_bool(val: Any, label: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{label} must be a bool")
    return val


def _validate_uint16_seq(vals: Any, label: str) -> List[int]:
    if isinstance(vals, (str, bytes, bytearray)):
        raise ValueError(f"{label} must be a sequence of uint16 integers")
    try:
        items = list(vals)
    except TypeError:
        raise ValueError(f"{label} must be a sequence of uint16 integers") from None
    return [_check_int(item, label, 0, 65535) for item in items]


def _validate_doc_id_int(val: Any) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0 or val > _MAX_DOC_ID:
        raise ValueError(f"doc_id must be an integer in [0, {_MAX_DOC_ID}]")
    return val


def _validate_effort(val: Any) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 1 or val > 100:
        raise ValueError("effort must be an integer between 1 and 100")
    return val


def _validate_precision(val: Any) -> str:
    if not isinstance(val, str) or val not in _VALID_PRECISIONS:
        raise ValueError("precision must be one of turbo, balanced, high, or exact")
    return val


def _validate_metric(val: Any) -> str:
    if not isinstance(val, str) or val.strip().lower() not in _VALID_METRICS:
        raise ValueError("metric must be cosine, dot, or l2")
    return val.strip()


@dataclass
class Doc:
    """Represents a document for ingestion or export."""

    id: str = ""
    vector: Sequence[float] = ()
    doc_id: Optional[int] = None
    date: Optional[int] = None
    category: Optional[int] = None
    no_ttl: bool = False
    ttl_days: Optional[int] = None
    text: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    database: Optional[str] = None
    sparse_indices: Optional[Sequence[int]] = None
    sparse_values: Optional[Sequence[float]] = None

    def to_dict(self) -> Dict[str, Any]:
        if self.id == "" and self.doc_id is None:
            raise ValueError("document requires a non-empty id or integer doc_id")
        if self.id != "":
            _escape_doc_id(self.id)
        vec = _validate_vector(self.vector)
        sparse = _validate_sparse(self.sparse_indices, self.sparse_values)
        out: Dict[str, Any] = {
            "vector": vec,
        }
        if self.id != "":
            out["id"] = self.id
        if self.doc_id is not None:
            out["doc_id"] = _validate_doc_id_int(self.doc_id)
        if sparse is not None:
            out["sparse_indices"] = sparse[0]
            out["sparse_values"] = sparse[1]
        if self.text is not None:
            if not isinstance(self.text, str):
                raise ValueError("text must be a string")
            if self.text != "":
                out["text"] = self.text
        if self.database:
            _validate_identifier(self.database, "database")
            out["database"] = self.database
        if self.date is not None:
            out["date"] = _check_int(self.date, "date", 0, 65535)
        if self.category is not None:
            out["category"] = _check_int(self.category, "category", 0, 65535)
        no_ttl_val = _check_bool(self.no_ttl, "no_ttl")
        if no_ttl_val:
            out["no_ttl"] = True
        if self.ttl_days is not None:
            ttl_val = _check_int(self.ttl_days, "ttl_days", 0, 65535)
            if no_ttl_val and ttl_val > 0:
                raise ValueError("cannot specify both no_ttl and ttl_days > 0")
            if ttl_val > 0:
                out["ttl_days"] = ttl_val
        if self.metadata is not None:
            out["metadata"] = self.metadata
        return out


@dataclass
class SearchRequest:
    """Specifies a dense vector, BM25 lexical, sparse vector, or hybrid search query."""

    tenant: str = ""
    k: int = 10
    vector: Optional[Sequence[float]] = None
    query_text: Optional[str] = None
    hybrid_alpha: Optional[float] = None
    sparse_indices: Optional[Sequence[int]] = None
    sparse_values: Optional[Sequence[float]] = None
    database: str = ""
    metadata_filter: Optional[Dict[str, Any]] = None
    offset: int = 0
    min_score: Optional[float] = None
    effort: Optional[int] = None
    precision: Optional[str] = None
    rerank_pool: Optional[int] = None
    nprobe: Optional[int] = None
    skip_meta: bool = False
    min_date: Optional[int] = None
    max_date: Optional[int] = None
    category: Optional[int] = None
    categories: Optional[Sequence[int]] = None
    min_doc_id: Optional[int] = None
    max_doc_id: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        vec = _validate_optional_vector(self.vector)
        sparse = _validate_sparse(self.sparse_indices, self.sparse_values)
        q_text = ""
        if self.query_text is not None:
            if not isinstance(self.query_text, str):
                raise ValueError("query_text must be a string")
            q_text = self.query_text.strip()
        if len(vec) == 0 and q_text == "" and sparse is None:
            raise ValueError("search requires a non-empty vector, query_text, or sparse_indices")

        out: Dict[str, Any] = {
            "k": _check_int(self.k, "k", 1, 1000),
        }
        if len(vec) > 0:
            out["vector"] = vec
        if q_text != "":
            out["query_text"] = self.query_text
        if self.hybrid_alpha is not None:
            out["hybrid_alpha"] = _validate_hybrid_alpha(self.hybrid_alpha)
        if sparse is not None:
            out["sparse_indices"] = sparse[0]
            out["sparse_values"] = sparse[1]
        if self.tenant != "":
            _validate_identifier(self.tenant, "tenant")
            out["tenant"] = self.tenant
        if self.database != "":
            _validate_identifier(self.database, "database")
            out["database"] = self.database
        if self.metadata_filter is not None:
            out["metadata_filter"] = self.metadata_filter
        offset_val = _check_int(self.offset, "offset", 0, 10000)
        if offset_val > 0:
            out["offset"] = offset_val
        if self.min_score is not None:
            out["min_score"] = _validate_min_score(self.min_score)
        if self.effort is not None:
            out["effort"] = _validate_effort(self.effort)
        if self.precision is not None and self.precision != "":
            out["precision"] = _validate_precision(self.precision)
        if self.rerank_pool is not None:
            rp_val = _check_int(self.rerank_pool, "rerank_pool", 0)
            if rp_val > 0:
                out["rerank_pool"] = rp_val
        if self.nprobe is not None:
            np_val = _check_int(self.nprobe, "nprobe", 0)
            if np_val > 0:
                out["nprobe"] = np_val
        if _check_bool(self.skip_meta, "skip_meta"):
            out["skip_meta"] = True
        if self.min_date is not None:
            out["min_date"] = _check_int(self.min_date, "min_date", 0, 65535)
        if self.max_date is not None:
            out["max_date"] = _check_int(self.max_date, "max_date", 0, 65535)
        if self.category is not None:
            out["category"] = _check_int(self.category, "category", 0, 65535)
        if self.categories is not None:
            cats = _validate_uint16_seq(self.categories, "categories")
            if cats:
                out["categories"] = cats
        if self.min_doc_id is not None:
            out["min_doc_id"] = _check_int(self.min_doc_id, "min_doc_id", 0, _MAX_DOC_ID)
        if self.max_doc_id is not None:
            out["max_doc_id"] = _check_int(self.max_doc_id, "max_doc_id", 0, _MAX_DOC_ID)
        return out


@dataclass
class TenantQuota:
    """Configures a tenant's commercial plan tier, limits, and suspension status."""

    plan: str = ""
    max_docs: int = 0
    max_bytes: int = 0
    max_qps: float = 0.0
    burst: int = 0
    suspended: bool = False

    def to_dict(self) -> Dict[str, Any]:
        if isinstance(self.max_qps, bool) or not isinstance(self.max_qps, (int, float)) or not math.isfinite(float(self.max_qps)) or float(self.max_qps) < 0:
            raise ValueError("max_qps must be a finite non-negative number")
        return {
            "plan": self.plan,
            "max_docs": _check_int(self.max_docs, "max_docs", 0, 0xFFFFFFFFFFFFFFFF),
            "max_bytes": _check_int(self.max_bytes, "max_bytes", 0, 0xFFFFFFFFFFFFFFFF),
            "max_qps": float(self.max_qps),
            "burst": _check_int(self.burst, "burst", 0, 0xFFFFFFFFFFFFFFFF),
            "suspended": _check_bool(self.suspended, "suspended"),
        }


class MassEngineClient:
    """Official Python SDK client for the MassEngine HTTP REST API."""

    def __init__(
        self,
        base_url: str = "http://localhost:8080",
        api_key: Optional[str] = None,
        timeout: float = 30.0,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    ) -> None:
        self.base_url = self._validate_base_url(base_url)
        self._api_key = self._validate_api_key(api_key)
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(float(timeout)) or timeout <= 0:
            raise ValueError("timeout must be a positive number")
        if isinstance(max_response_bytes, bool) or not isinstance(max_response_bytes, int) or max_response_bytes <= 0:
            raise ValueError("max_response_bytes must be a positive integer")
        self.timeout = float(timeout)
        self.max_response_bytes = max_response_bytes

        ssl_ctx = ssl.create_default_context()
        ssl_ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        self._opener = urllib.request.build_opener(
            _NoRedirectHandler(),
            urllib.request.HTTPSHandler(context=ssl_ctx),
        )

    def __repr__(self) -> str:
        masked = "***" if self._api_key else None
        return f"MassEngineClient(base_url={self.base_url!r}, api_key={masked!r})"

    @staticmethod
    def _validate_base_url(base_url: str) -> str:
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base_url must be a valid http or https URL")
        cleaned = base_url.strip().rstrip("/")
        if any(ord(ch) <= 0x20 or ord(ch) == 0x7F or ch in ("?", "#", "\\") for ch in cleaned):
            raise ValueError("base_url contains invalid characters")
        parsed = urllib.parse.urlsplit(cleaned)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.netloc
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("base_url must use http or https scheme with a valid host")
        if any(seg in (".", "..") for seg in parsed.path.split("/")):
            raise ValueError("base_url must not contain dot path segments")
        return cleaned

    @staticmethod
    def _validate_api_key(api_key: Optional[str]) -> Optional[str]:
        if api_key is None or api_key == "":
            return None
        if not isinstance(api_key, str):
            raise ValueError("invalid api_key format")
        trimmed = api_key.strip(" \t")
        if not trimmed or not all(0x21 <= ord(ch) <= 0x7E for ch in trimmed):
            raise ValueError("invalid api_key format")
        return trimmed

    def _headers(self, content_type: Optional[str] = "application/json") -> Dict[str, str]:
        hdrs: Dict[str, str] = {"User-Agent": USER_AGENT}
        if content_type:
            hdrs["Content-Type"] = content_type
        if self._api_key:
            hdrs["Authorization"] = f"Bearer {self._api_key}"
        return hdrs

    def _read_bounded(self, resp: Any) -> bytes:
        raw: bytes = resp.read(self.max_response_bytes + 1)
        if len(raw) > self.max_response_bytes:
            status = int(getattr(resp, "status", 200) or 200)
            raise MassEngineError(
                status,
                f"response body exceeds max_response_bytes ({self.max_response_bytes})",
            )
        return raw

    @staticmethod
    def _decode_error(e: urllib.error.HTTPError) -> MassEngineError:
        try:
            raw_err = e.read(MAX_ERROR_RESPONSE_BYTES).decode("utf-8", errors="replace")
        finally:
            try:
                e.close()
            except Exception:
                pass
        return MassEngineError(e.code, _extract_error_message(raw_err))

    def _request_json(
        self,
        method: str,
        path: str,
        body: Optional[Any] = None,
    ) -> Any:
        data: Optional[bytes] = None
        content_type: Optional[str] = None
        if body is not None:
            data = json.dumps(body, allow_nan=False).encode("utf-8")
            content_type = "application/json"

        req = urllib.request.Request(
            url=f"{self.base_url}{path}",
            data=data,
            headers=self._headers(content_type),
            method=method,
        )
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                status = int(getattr(resp, "status", 200) or 200)
                raw = self._read_bounded(resp)
                if status < 200 or status >= 300:
                    raise MassEngineError(status, _extract_error_message(raw.decode("utf-8", errors="replace")))
                if not raw:
                    return None
                return json.loads(raw.decode("utf-8"))
        except urllib.error.HTTPError as e:
            raise self._decode_error(e) from None

    @staticmethod
    def _esc(segment: str) -> str:
        return _validate_segment(segment)

    @classmethod
    def _esc_tenant(cls, tenant: str) -> str:
        return _validate_identifier(tenant, "tenant")

    @classmethod
    def _esc_database(cls, database: str) -> str:
        return _validate_identifier(database, "database")

    @classmethod
    def _esc_doc_id(cls, doc_id: str) -> str:
        return _escape_doc_id(doc_id)

    @classmethod
    def _validate_optional_tenant(cls, tenant: str) -> str:
        if not isinstance(tenant, str):
            raise ValueError("invalid tenant identifier")
        if tenant == "":
            return ""
        return cls._esc_tenant(tenant)

    @classmethod
    def _validate_optional_database(cls, database: str) -> str:
        if not isinstance(database, str):
            raise ValueError("invalid database identifier")
        if database == "":
            return ""
        cls._esc_database(database)
        return database

    @classmethod
    def _append_db_query(cls, base_path: str, database: str) -> str:
        db = cls._validate_optional_database(database)
        if not db:
            return base_path
        return f"{base_path}?database={urllib.parse.quote(db, safe='')}"

    @classmethod
    def _serialize_doc(cls, d: Union[Doc, Dict[str, Any]]) -> Dict[str, Any]:
        if isinstance(d, Doc):
            return d.to_dict()
        if not isinstance(d, dict):
            raise ValueError("document must be a Doc or dict")
        raw_id = d.get("id")
        raw_doc_id = d.get("doc_id")
        if (raw_id is None or raw_id == "") and raw_doc_id is None:
            raise ValueError("document requires a non-empty id or integer doc_id")
        if raw_id is not None and raw_id != "":
            cls._esc_doc_id(raw_id)  # type: ignore[arg-type]
        if raw_doc_id is not None:
            _validate_doc_id_int(raw_doc_id)
        if "vector" not in d:
            raise ValueError("document requires a non-empty vector")
        out = dict(d)
        out["vector"] = _validate_vector(d.get("vector"))
        if "sparse_indices" in d or "sparse_values" in d:
            sparse = _validate_sparse(d.get("sparse_indices"), d.get("sparse_values"))
            if sparse is not None:
                out["sparse_indices"] = sparse[0]
                out["sparse_values"] = sparse[1]
        if d.get("text") is not None:
            if not isinstance(d["text"], str):
                raise ValueError("text must be a string")
        if d.get("database"):
            cls._esc_database(d["database"])
        if d.get("date") is not None:
            out["date"] = _check_int(d["date"], "date", 0, 65535)
        if d.get("category") is not None:
            out["category"] = _check_int(d["category"], "category", 0, 65535)
        no_ttl_val = False
        if "no_ttl" in d and d["no_ttl"] is not None:
            no_ttl_val = _check_bool(d["no_ttl"], "no_ttl")
            out["no_ttl"] = no_ttl_val
        if d.get("ttl_days") is not None:
            ttl_val = _check_int(d["ttl_days"], "ttl_days", 0, 65535)
            if no_ttl_val and ttl_val > 0:
                raise ValueError("cannot specify both no_ttl and ttl_days > 0")
            out["ttl_days"] = ttl_val
        return out

    def ingest(
        self,
        tenant: str,
        docs: Sequence[Union[Doc, Dict[str, Any]]],
        *,
        database: str = "",
    ) -> Dict[str, Any]:
        """Inserts or upserts a batch of documents into `tenant` (or the bound `mk_...` key's tenant when empty)."""
        esc_tenant = self._validate_optional_tenant(tenant)
        db = self._validate_optional_database(database)
        if not docs:
            raise ValueError("docs must be non-empty")
        serialized = [self._serialize_doc(d) for d in docs]
        path = "/v1/ingest" if esc_tenant == "" else f"/v1/tenants/{esc_tenant}/ingest"
        body: Dict[str, Any] = {"docs": serialized}
        if db:
            body["database"] = db
        return self._request_json("POST", path, body)

    def search(
        self,
        tenant: str = "",
        *,
        vector: Optional[Sequence[float]] = None,
        query_text: Optional[str] = None,
        hybrid_alpha: Optional[float] = None,
        sparse_indices: Optional[Sequence[int]] = None,
        sparse_values: Optional[Sequence[float]] = None,
        database: str = "",
        k: int = 10,
        metadata_filter: Optional[Dict[str, Any]] = None,
        offset: int = 0,
        min_score: Optional[float] = None,
        effort: Optional[int] = None,
        precision: Optional[str] = None,
        rerank_pool: Optional[int] = None,
        nprobe: Optional[int] = None,
        skip_meta: bool = False,
        min_date: Optional[int] = None,
        max_date: Optional[int] = None,
        category: Optional[int] = None,
        categories: Optional[Sequence[int]] = None,
        min_doc_id: Optional[int] = None,
        max_doc_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Executes a dense vector, BM25 lexical, sparse vector, or hybrid search query."""
        sr = SearchRequest(
            tenant=tenant,
            k=k,
            vector=vector,
            query_text=query_text,
            hybrid_alpha=hybrid_alpha,
            sparse_indices=sparse_indices,
            sparse_values=sparse_values,
            database=database,
            metadata_filter=metadata_filter,
            offset=offset,
            min_score=min_score,
            effort=effort,
            precision=precision,
            rerank_pool=rerank_pool,
            nprobe=nprobe,
            skip_meta=skip_meta,
            min_date=min_date,
            max_date=max_date,
            category=category,
            categories=categories,
            min_doc_id=min_doc_id,
            max_doc_id=max_doc_id,
        )
        return self._request_json("POST", "/v1/search", sr.to_dict())

    def batch_search(
        self,
        queries: Sequence[Union[SearchRequest, Dict[str, Any]]],
        *,
        tenant: str = "",
        database: str = "",
    ) -> Dict[str, Any]:
        """Executes multiple dense, lexical, sparse, or hybrid search queries in a single round-trip."""
        if not queries or len(queries) > _MAX_BATCH_SEARCH_SIZE:
            raise ValueError(f"queries length must be between 1 and {_MAX_BATCH_SEARCH_SIZE}")
        esc_tenant = self._validate_optional_tenant(tenant)
        db = self._validate_optional_database(database)
        serialized: List[Dict[str, Any]] = []
        for q in queries:
            if isinstance(q, SearchRequest):
                serialized.append(q.to_dict())
            elif isinstance(q, dict):
                q_copy = dict(q)
                vec = _validate_optional_vector(q_copy.get("vector"))
                sparse = _validate_sparse(q_copy.get("sparse_indices"), q_copy.get("sparse_values"))
                q_text_raw = q_copy.get("query_text")
                q_text = ""
                if q_text_raw is not None:
                    if not isinstance(q_text_raw, str):
                        raise ValueError("query_text must be a string")
                    q_text = q_text_raw.strip()
                if len(vec) == 0 and q_text == "" and sparse is None:
                    raise ValueError("search requires a non-empty vector, query_text, or sparse_indices")
                if len(vec) > 0:
                    q_copy["vector"] = vec
                else:
                    q_copy.pop("vector", None)
                if sparse is not None:
                    q_copy["sparse_indices"] = sparse[0]
                    q_copy["sparse_values"] = sparse[1]
                if "k" in q_copy and q_copy["k"] is not None:
                    q_copy["k"] = _check_int(q_copy["k"], "k", 1, 1000)
                if q_copy.get("offset") is not None:
                    q_copy["offset"] = _check_int(q_copy["offset"], "offset", 0, 10000)
                if q_copy.get("rerank_pool") is not None:
                    q_copy["rerank_pool"] = _check_int(q_copy["rerank_pool"], "rerank_pool", 0)
                if q_copy.get("nprobe") is not None:
                    q_copy["nprobe"] = _check_int(q_copy["nprobe"], "nprobe", 0)
                if "skip_meta" in q_copy and q_copy["skip_meta"] is not None:
                    q_copy["skip_meta"] = _check_bool(q_copy["skip_meta"], "skip_meta")
                if q_copy.get("min_date") is not None:
                    q_copy["min_date"] = _check_int(q_copy["min_date"], "min_date", 0, 65535)
                if q_copy.get("max_date") is not None:
                    q_copy["max_date"] = _check_int(q_copy["max_date"], "max_date", 0, 65535)
                if q_copy.get("category") is not None:
                    q_copy["category"] = _check_int(q_copy["category"], "category", 0, 65535)
                if q_copy.get("categories") is not None:
                    q_copy["categories"] = _validate_uint16_seq(q_copy["categories"], "categories")
                if q_copy.get("min_doc_id") is not None:
                    q_copy["min_doc_id"] = _check_int(q_copy["min_doc_id"], "min_doc_id", 0, _MAX_DOC_ID)
                if q_copy.get("max_doc_id") is not None:
                    q_copy["max_doc_id"] = _check_int(q_copy["max_doc_id"], "max_doc_id", 0, _MAX_DOC_ID)
                if q_copy.get("hybrid_alpha") is not None:
                    q_copy["hybrid_alpha"] = _validate_hybrid_alpha(q_copy["hybrid_alpha"])
                if q_copy.get("min_score") is not None:
                    q_copy["min_score"] = _validate_min_score(q_copy["min_score"])
                if q_copy.get("effort") is not None:
                    q_copy["effort"] = _validate_effort(q_copy["effort"])
                if q_copy.get("precision") is not None and q_copy.get("precision") != "":
                    q_copy["precision"] = _validate_precision(q_copy["precision"])
                if q_copy.get("tenant"):
                    self._esc_tenant(q_copy["tenant"])
                if q_copy.get("database"):
                    self._esc_database(q_copy["database"])
                serialized.append(q_copy)
            else:
                raise ValueError("each query must be a SearchRequest or dict")
        body: Dict[str, Any] = {"queries": serialized}
        if esc_tenant != "":
            body["tenant"] = tenant
        if db:
            body["database"] = db
        return self._request_json("POST", "/v1/search/batch", body)

    def _doc_path(self, tenant: str, doc_id: str, database: str = "") -> str:
        esc_tenant = self._validate_optional_tenant(tenant)
        esc_id = self._esc_doc_id(doc_id)
        base = f"/v1/docs/{esc_id}" if esc_tenant == "" else f"/v1/tenants/{esc_tenant}/docs/{esc_id}"
        return self._append_db_query(base, database)

    def get_doc(self, tenant: str, doc_id: str, *, database: str = "") -> Dict[str, Any]:
        """Fetches a document's metadata by ID, optionally scoped to `database`."""
        return self._request_json("GET", self._doc_path(tenant, doc_id, database))

    def patch_doc(
        self,
        tenant: str,
        doc_id: str,
        *,
        database: str = "",
        metadata: Optional[Dict[str, Any]] = None,
        text: Optional[str] = None,
        clear_text: bool = False,
        sparse_indices: Optional[Sequence[int]] = None,
        sparse_values: Optional[Sequence[float]] = None,
        date: Optional[int] = None,
        category: Optional[int] = None,
        ttl_days: Optional[int] = None,
        no_ttl: Optional[bool] = None,
        replace_metadata: bool = False,
    ) -> Dict[str, Any]:
        """Updates a document's metadata, text, sparse vector, date, category, or TTL settings in place."""
        db = self._validate_optional_database(database)
        clear_txt = _check_bool(clear_text, "clear_text")
        if clear_txt and text is not None:
            raise ValueError("cannot specify both text and clear_text=True")
        sparse = _validate_sparse(sparse_indices, sparse_values)
        body: Dict[str, Any] = {}
        if db:
            body["database"] = db
        if metadata is not None:
            body["metadata"] = metadata
        if clear_txt:
            body["text"] = None
        elif text is not None:
            if not isinstance(text, str):
                raise ValueError("text must be a string")
            body["text"] = text
        if sparse is not None:
            body["sparse_indices"] = sparse[0]
            body["sparse_values"] = sparse[1]
        if date is not None:
            body["date"] = _check_int(date, "date", 0, 65535)
        if category is not None:
            body["category"] = _check_int(category, "category", 0, 65535)
        no_ttl_val = False
        if no_ttl is not None:
            no_ttl_val = _check_bool(no_ttl, "no_ttl")
            body["no_ttl"] = no_ttl_val
        if ttl_days is not None:
            ttl_val = _check_int(ttl_days, "ttl_days", 0, 65535)
            if no_ttl_val and ttl_val > 0:
                raise ValueError("cannot specify both no_ttl and ttl_days > 0")
            body["ttl_days"] = ttl_val
        if _check_bool(replace_metadata, "replace_metadata"):
            body["replace_metadata"] = True
        return self._request_json("PATCH", self._doc_path(tenant, doc_id), body)

    def batch_get_docs(
        self,
        tenant: str,
        ids: Sequence[str],
        *,
        database: str = "",
    ) -> List[Dict[str, Any]]:
        """Fetches multiple documents by ID in a single request."""
        esc_tenant = self._validate_optional_tenant(tenant)
        db = self._validate_optional_database(database)
        id_list = list(ids)
        if not id_list or len(id_list) > _MAX_BATCH_GET_SIZE:
            raise ValueError(f"ids length must be between 1 and {_MAX_BATCH_GET_SIZE}")
        for doc_id in id_list:
            self._esc_doc_id(doc_id)
        path = "/v1/docs/batch-get" if esc_tenant == "" else f"/v1/tenants/{esc_tenant}/docs/batch-get"
        body: Dict[str, Any] = {"ids": id_list}
        if db:
            body["database"] = db
        resp = self._request_json("POST", path, body)
        return resp.get("docs", [])

    def delete_doc(self, tenant: str, doc_id: str, *, database: str = "") -> Dict[str, Any]:
        """Deletes a document by ID, optionally scoped to `database`."""
        return self._request_json("DELETE", self._doc_path(tenant, doc_id, database))

    def import_tenant(
        self,
        tenant: str,
        docs: Iterable[Union[Doc, Dict[str, Any]]],
        *,
        database: str = "",
        batch_size: int = 0,
    ) -> int:
        """Streams a collection of documents into `tenant` via NDJSON."""
        esc_tenant = self._validate_optional_tenant(tenant)
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 0 or batch_size > 4096:
            raise ValueError("batch_size must be between 1 and 4096")
        base_path = "/v1/import" if esc_tenant == "" else f"/v1/tenants/{esc_tenant}/import"
        path = self._append_db_query(base_path, database)
        if batch_size > 0:
            sep = "&" if "?" in path else "?"
            path = f"{path}{sep}batch_size={batch_size}"
        lines = [json.dumps(self._serialize_doc(d), allow_nan=False) for d in docs]
        payload = ("\n".join(lines) + "\n").encode("utf-8")
        req = urllib.request.Request(
            url=f"{self.base_url}{path}",
            data=payload,
            headers=self._headers("application/x-ndjson"),
            method="POST",
        )
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                status = int(getattr(resp, "status", 200) or 200)
                if status < 200 or status >= 300:
                    raw_err = resp.read(MAX_ERROR_RESPONSE_BYTES).decode("utf-8", errors="replace")
                    raise MassEngineError(status, _extract_error_message(raw_err))
                raw = self._read_bounded(resp)
                out = json.loads(raw.decode("utf-8"))
                return int(out.get("imported", 0))
        except urllib.error.HTTPError as e:
            raise self._decode_error(e) from None

    def iter_export_tenant(self, tenant: str = "", *, database: str = "") -> Iterator[Dict[str, Any]]:
        """Streams live documents belonging to `tenant` line-by-line via NDJSON in constant memory."""
        esc_tenant = self._validate_optional_tenant(tenant)
        base_path = "/v1/export" if esc_tenant == "" else f"/v1/tenants/{esc_tenant}/export"
        path = self._append_db_query(base_path, database)
        req = urllib.request.Request(
            url=f"{self.base_url}{path}",
            headers=self._headers(None),
            method="GET",
        )
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                status = int(getattr(resp, "status", 200) or 200)
                if status < 200 or status >= 300:
                    raw_err = resp.read(MAX_ERROR_RESPONSE_BYTES).decode("utf-8", errors="replace")
                    raise MassEngineError(status, _extract_error_message(raw_err))
                buf = b""
                while True:
                    chunk: bytes = resp.readline(_MAX_LINE_READ_CHUNK)
                    if not chunk:
                        break
                    buf += chunk
                    if len(buf) > _MAX_STREAM_LINE_BYTES:
                        raise MassEngineError(
                            status,
                            f"NDJSON record exceeds maximum line length ({_MAX_STREAM_LINE_BYTES} bytes)",
                        )
                    if buf.endswith(b"\n"):
                        line = buf.decode("utf-8").strip()
                        buf = b""
                        if line:
                            yield json.loads(line)
                if buf:
                    line = buf.decode("utf-8").strip()
                    if line:
                        yield json.loads(line)
        except urllib.error.HTTPError as e:
            raise self._decode_error(e) from None

    def export_tenant(self, tenant: str = "", *, database: str = "") -> List[Dict[str, Any]]:
        """Exports live documents belonging to `tenant` via streaming NDJSON (prefer `iter_export_tenant` for multi-GB corpora)."""
        esc_tenant = self._validate_optional_tenant(tenant)
        base_path = "/v1/export" if esc_tenant == "" else f"/v1/tenants/{esc_tenant}/export"
        path = self._append_db_query(base_path, database)
        req = urllib.request.Request(
            url=f"{self.base_url}{path}",
            headers=self._headers(None),
            method="GET",
        )
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                status = int(getattr(resp, "status", 200) or 200)
                if status < 200 or status >= 300:
                    raw_err = resp.read(MAX_ERROR_RESPONSE_BYTES).decode("utf-8", errors="replace")
                    raise MassEngineError(status, _extract_error_message(raw_err))
                docs: List[Dict[str, Any]] = []
                total_bytes = 0
                buf = b""
                while True:
                    remaining = self.max_response_bytes - total_bytes + 1
                    read_limit = min(remaining, _MAX_LINE_READ_CHUNK)
                    chunk: bytes = resp.readline(max(1, read_limit))
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > self.max_response_bytes:
                        raise MassEngineError(
                            status,
                            f"response body exceeds max_response_bytes ({self.max_response_bytes})",
                        )
                    buf += chunk
                    if buf.endswith(b"\n"):
                        line = buf.decode("utf-8").strip()
                        buf = b""
                        if line:
                            docs.append(json.loads(line))
                if buf:
                    line = buf.decode("utf-8").strip()
                    if line:
                        docs.append(json.loads(line))
                return docs
        except urllib.error.HTTPError as e:
            raise self._decode_error(e) from None

    def list_databases(self, tenant: str = "") -> List[Dict[str, Any]]:
        """Lists all databases configured under `tenant` (or the bound `mk_...` key's tenant)."""
        esc_tenant = self._validate_optional_tenant(tenant)
        path = "/v1/databases" if esc_tenant == "" else f"/v1/tenants/{esc_tenant}/databases"
        resp = self._request_json("GET", path)
        if isinstance(resp, dict):
            return resp.get("databases") or resp.get("partitions") or []
        return []

    def create_database(
        self,
        tenant: str,
        database: str,
        *,
        num_shards: int = 0,
        rf: int = 0,
        dim: int = 0,
        metric: str = "",
        data_type: str = "",
        mode: str = "",
        no_ttl: bool = False,
        ttl_days: int = 0,
        time_bucket_days: int = 0,
        hot_days: int = 0,
        append_only: bool = False,
    ) -> Dict[str, Any]:
        """Creates or updates a named database under `tenant` (or the bound `mk_...` key's tenant)."""
        esc_tenant = self._validate_optional_tenant(tenant)
        self._esc_database(database)
        ns_val = _check_int(num_shards, "num_shards", 0)
        rf_val = _check_int(rf, "rf", 0)
        dim_val = _check_int(dim, "dim", 0, _MAX_VECTOR_DIM)
        no_ttl_val = _check_bool(no_ttl, "no_ttl")
        ttl_val = _check_int(ttl_days, "ttl_days", 0, 65535)
        if no_ttl_val and ttl_val > 0:
            raise ValueError("cannot specify both no_ttl=True and ttl_days > 0")
        metric_val = _validate_metric(metric) if metric != "" else ""
        tb_val = _check_int(time_bucket_days, "time_bucket_days", 0, 3650)
        hot_val = _check_int(hot_days, "hot_days", 0, 65535)
        ao_val = _check_bool(append_only, "append_only")
        path = "/v1/databases" if esc_tenant == "" else f"/v1/tenants/{esc_tenant}/databases"
        body: Dict[str, Any] = {"database": database}
        if ns_val > 0:
            body["num_shards"] = ns_val
        if rf_val > 0:
            body["rf"] = rf_val
        if dim_val > 0:
            body["dim"] = dim_val
        if metric_val:
            body["metric"] = metric_val
        if data_type:
            body["data_type"] = data_type
        if mode:
            body["mode"] = mode
        if no_ttl_val:
            body["no_ttl"] = True
        if ttl_val > 0:
            body["ttl_days"] = ttl_val
        if tb_val > 0:
            body["time_bucket_days"] = tb_val
        if hot_val > 0:
            body["hot_days"] = hot_val
        if ao_val:
            body["append_only"] = True
        resp = self._request_json("POST", path, body)
        if isinstance(resp, dict) and isinstance(resp.get("database"), dict):
            db_obj = dict(resp["database"])
            if not db_obj.get("database"):
                db_obj["database"] = resp.get("partition") or database
            return db_obj
        return resp

    def get_database(self, tenant: str, database: str) -> Dict[str, Any]:
        """Fetches metadata and volume statistics for a single named database."""
        esc_tenant = self._validate_optional_tenant(tenant)
        esc_db = self._esc_database(database)
        path = f"/v1/databases/{esc_db}" if esc_tenant == "" else f"/v1/tenants/{esc_tenant}/databases/{esc_db}"
        try:
            resp = self._request_json("GET", path)
        except MassEngineError as err:
            if err.status_code != 405:
                raise
            for item in self.list_databases(tenant):
                if item.get("database") == database or item.get("partition") == database:
                    return item
            raise MassEngineError(404, "database not found") from None

        if isinstance(resp, dict) and isinstance(resp.get("database"), dict):
            out = dict(resp["database"])
        elif isinstance(resp, dict):
            out = dict(resp)
        else:
            out = {}
        if not out.get("database"):
            out["database"] = database
        return out

    def delete_database(self, tenant: str, database: str) -> int:
        """Deletes all documents and state for a named database."""
        esc_tenant = self._validate_optional_tenant(tenant)
        esc_db = self._esc_database(database)
        path = f"/v1/databases/{esc_db}" if esc_tenant == "" else f"/v1/tenants/{esc_tenant}/databases/{esc_db}"
        resp = self._request_json("DELETE", path)
        return int(resp.get("docs_deleted", 0))

    def create_tenant_key(self, tenant: str, key: str = "") -> str:
        """Creates or registers a tenant-scoped RBAC API key (requires admin key)."""
        if key != "":
            validated = self._validate_api_key(key)
            if validated != key:
                raise ValueError("custom API key must not contain leading or trailing whitespace")
        resp = self._request_json(
            "POST",
            f"/v1/tenants/{self._esc_tenant(tenant)}/keys",
            {"key": key},
        )
        return str(resp["key"])

    def revoke_tenant_key(self, tenant: str, key: str) -> Dict[str, Any]:
        """Revokes a tenant-scoped RBAC API key (requires admin key)."""
        validated = self._validate_api_key(key)
        if not validated or validated != key:
            raise ValueError("valid non-empty API key is required for revocation")
        return self._request_json(
            "DELETE",
            f"/v1/tenants/{self._esc_tenant(tenant)}/keys",
            {"key": key},
        )

    def set_tenant_quota(
        self,
        tenant: str,
        quota: Union[TenantQuota, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Sets a tenant's plan tier, max_docs/max_bytes caps, max_qps limit, and suspension status."""
        if isinstance(quota, TenantQuota):
            q_dict = quota.to_dict()
        elif isinstance(quota, dict):
            q_dict = dict(quota)
            if q_dict.get("max_docs") is not None:
                q_dict["max_docs"] = _check_int(q_dict["max_docs"], "max_docs", 0, 0xFFFFFFFFFFFFFFFF)
            if q_dict.get("max_bytes") is not None:
                q_dict["max_bytes"] = _check_int(q_dict["max_bytes"], "max_bytes", 0, 0xFFFFFFFFFFFFFFFF)
            if q_dict.get("burst") is not None:
                q_dict["burst"] = _check_int(q_dict["burst"], "burst", 0, 0xFFFFFFFFFFFFFFFF)
            if q_dict.get("max_qps") is not None:
                qps = q_dict["max_qps"]
                if isinstance(qps, bool) or not isinstance(qps, (int, float)) or not math.isfinite(float(qps)) or float(qps) < 0:
                    raise ValueError("max_qps must be a finite non-negative number")
                q_dict["max_qps"] = float(qps)
            if "suspended" in q_dict and q_dict["suspended"] is not None:
                q_dict["suspended"] = _check_bool(q_dict["suspended"], "suspended")
        else:
            raise ValueError("quota must be a TenantQuota or dict")
        resp = self._request_json(
            "PUT",
            f"/v1/tenants/{self._esc_tenant(tenant)}/quota",
            q_dict,
        )
        return resp.get("quota", resp)

    def get_tenant_quota(self, tenant: str) -> Dict[str, Any]:
        """Retrieves the active quota configuration for `tenant`."""
        resp = self._request_json(
            "GET",
            f"/v1/tenants/{self._esc_tenant(tenant)}/quota",
        )
        return resp.get("quota", resp)

    def get_tenant_usage(self, tenant: str) -> Dict[str, Any]:
        """Returns cumulative billable read/write counters, byte footprint, and latency stats for `tenant`."""
        return self._request_json(
            "GET",
            f"/v1/tenants/{self._esc_tenant(tenant)}/usage",
        )

    def list_usage(self) -> Dict[str, Any]:
        """Returns the cluster-wide billable usage report across all tenants (admin key)."""
        return self._request_json("GET", "/v1/usage")

    def list_tenants(self) -> List[Dict[str, Any]]:
        """Lists all known tenants sorted by name (admin key)."""
        resp = self._request_json("GET", "/v1/tenants")
        return resp.get("tenants", [])

    def get_tenant(self, tenant: str, *, database: str = "") -> Dict[str, Any]:
        """Returns document and storage volume metadata for `tenant` (or optional `database`)."""
        path = self._append_db_query(f"/v1/tenants/{self._esc_tenant(tenant)}", database)
        return self._request_json("GET", path)

    def delete_tenant(self, tenant: str) -> int:
        """Deletes all documents and state for `tenant` (admin key)."""
        resp = self._request_json("DELETE", f"/v1/tenants/{self._esc_tenant(tenant)}")
        return int(resp.get("docs_deleted", 0))

    def flush(self) -> Dict[str, Any]:
        """Persists buffered writes to durable storage (admin key)."""
        return self._request_json("POST", "/v1/flush")

    def compact(self) -> Dict[str, Any]:
        """Optimizes storage segments (admin key)."""
        return self._request_json("POST", "/v1/compact")

    def ready(self) -> Dict[str, Any]:
        """Checks service readiness, returning ReadyStatus for both HTTP 200 and 503 JSON responses."""
        req = urllib.request.Request(
            url=f"{self.base_url}/v1/ready",
            headers=self._headers(None),
            method="GET",
        )

        def _parse_ready(status: int, raw: bytes) -> Dict[str, Any]:
            text = raw.decode("utf-8", errors="replace")
            try:
                parsed = json.loads(text)
            except Exception:
                raise MassEngineError(status, _extract_error_message(text)) from None
            if not isinstance(parsed, dict) or not isinstance(parsed.get("ready"), bool):
                raise MassEngineError(status, _extract_error_message(text))
            shards_raw = parsed.get("unavailable_shards")
            parsed["unavailable_shards"] = [int(s) for s in shards_raw] if shards_raw else []
            return parsed

        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                status = int(getattr(resp, "status", 200) or 200)
                raw = self._read_bounded(resp)
                if (200 <= status < 300) or status == 503:
                    return _parse_ready(status, raw)
                raise MassEngineError(status, _extract_error_message(raw.decode("utf-8", errors="replace")))
        except urllib.error.HTTPError as e:
            if e.code == 503:
                try:
                    raw = e.read(self.max_response_bytes + 1)
                finally:
                    try:
                        e.close()
                    except Exception:
                        pass
                if len(raw) > self.max_response_bytes:
                    raise MassEngineError(
                        503,
                        f"response body exceeds max_response_bytes ({self.max_response_bytes})",
                    ) from None
                return _parse_ready(503, raw)
            raise self._decode_error(e) from None

    def health(self) -> Dict[str, Any]:
        """Checks gateway health."""
        return self._request_json("GET", "/v1/health")
