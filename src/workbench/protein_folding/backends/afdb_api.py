from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, TypeAdapter

from workbench.protein_folding.backends.base import FoldingRequest, FoldingResult
from workbench.protein_folding.confidence_qc import read_confidence
from workbench.shared.audit import digest_file, json_bytes
from workbench.shared.schemas import Contract, EvidenceSource, Sha256

ORIGIN = "https://alphafold.ebi.ac.uk"
AFDB_LICENSE = "CC-BY-4.0 https://alphafold.ebi.ac.uk/faq"


class Record(BaseModel):
    uniprotAccession: str
    latestVersion: int
    cifUrl: str
    paeDocUrl: str | None = None
    amAnnotationsUrl: str | None = None


def select_record(raw: bytes, accession: str) -> Record:
    records = TypeAdapter(list[Record]).validate_json(raw)
    matches = [record for record in records if record.uniprotAccession == accession]
    if len(matches) != 1:
        raise ValueError(f"expected one AlphaFold DB record for {accession}, found {len(matches)}")
    return matches[0]


class CachedPrediction(Contract):
    version: str
    cif: Sha256
    pae: Sha256 | None = None
    variants: Sha256 | None = None


def accession_for_afdb(request: FoldingRequest) -> str:
    if request.uniprot_id is None or request.ligand_smiles is not None:
        raise ValueError("AlphaFold DB supports accession-only structure retrieval")
    return request.uniprot_id


def build_result(
    cif: Path, version: str, source: EvidenceSource, pae: Path | None, variants: Path | None,
) -> FoldingResult:
    return FoldingResult(
        cif=cif, cif_sha256=digest_file(cif), per_residue=read_confidence(cif),
        pae=pae, annotations=variants, provider="alphafold_db", version=version,
        license_ref=AFDB_LICENSE, source=source,
    )


class FixtureAlphaFold:
    def __init__(self, directory: Path):
        self.directory = directory

    def fetch_or_fold(self, request: FoldingRequest) -> FoldingResult:
        record = select_record((self.directory / "metadata.json").read_bytes(), accession_for_afdb(request))
        pae = self.directory / "pae.json.gz"
        variants = self.directory / "variants.csv.gz"
        return build_result(
            self.directory / "prediction.cif", str(record.latestVersion), "fixture",
            pae if pae.is_file() else None, variants if variants.is_file() else None,
        )


class AlphaFoldDB:
    def __init__(self, cache: Path, client: httpx.Client | None = None):
        self.cache = cache
        self.client = client

    def _download(self, url: str) -> bytes:
        target = urlsplit(url)
        if (target.scheme, target.netloc) != ("https", "alphafold.ebi.ac.uk"):
            raise ValueError("unexpected AlphaFold DB artifact origin")
        if self.client is None:
            raise ValueError("offline AlphaFold DB cache miss")
        for attempt in range(3):
            try:
                response = self.client.get(url, timeout=20, follow_redirects=False)
                response.raise_for_status()
                return response.content
            except httpx.TransportError:
                if attempt == 2:
                    raise
            except httpx.HTTPStatusError as error:
                if attempt == 2 or error.response.status_code not in {429, 500, 502, 503, 504}:
                    raise
        raise RuntimeError("download retry loop exhausted")

    def _store(self, directory: Path, url: str | None, suffix: str) -> str | None:
        if url is None:
            return None
        data = self._download(url)
        with NamedTemporaryFile(dir=directory, delete=False) as stream:
            stream.write(data)
        path = Path(stream.name)
        try:
            digest = digest_file(path)
            path.replace(directory / f"{digest}.{suffix}")
            return digest
        finally:
            path.unlink(missing_ok=True)

    def fetch_or_fold(self, request: FoldingRequest) -> FoldingResult:
        accession = accession_for_afdb(request)
        entry = self.cache / accession
        index = entry / "latest.json"
        if not index.is_file():
            record = select_record(self._download(f"{ORIGIN}/api/prediction/{accession}"), accession)
            directory = entry / str(record.latestVersion)
            directory.mkdir(parents=True, exist_ok=True)
            cif = self._store(directory, record.cifUrl, "cif")
            assert cif is not None
            cached = CachedPrediction(
                version=str(record.latestVersion), cif=cif,
                pae=self._store(directory, record.paeDocUrl, "json"),
                variants=self._store(directory, record.amAnnotationsUrl, "csv"),
            )
            with NamedTemporaryFile(dir=entry, delete=False) as stream:
                stream.write(json_bytes(cached))
            Path(stream.name).replace(index)
        else:
            cached = CachedPrediction.model_validate_json(index.read_bytes())
        if not cached.version.isdecimal():
            raise ValueError("invalid cached model version")
        directory = entry / cached.version

        def verify(digest: str | None, suffix: str) -> Path | None:
            if digest is None:
                return None
            path = directory / f"{digest}.{suffix}"
            if digest_file(path) != digest:
                raise ValueError("AlphaFold DB cache checksum mismatch")
            return path

        cif_path = verify(cached.cif, "cif")
        assert cif_path is not None
        return build_result(
            cif_path, cached.version, "retrieved", verify(cached.pae, "json"), verify(cached.variants, "csv")
        )
