"""HDF5 storage backend for pytcl data persistence.

Provides efficient storage of large numerical arrays using HDF5.
h5py is a core pytcl dependency (see pyproject.toml); no optional
install step is needed.
"""

import json
from pathlib import Path
from types import TracebackType
from typing import Any, Dict, List, Optional, Union

import h5py
import numpy as np
from numpy.typing import ArrayLike, NDArray

from pytcl.io.storage import StorageBackend, _check_storable_dtype


def _decodes_to_json_str(value: str) -> bool:
    try:
        return isinstance(json.loads(value), str)
    except json.JSONDecodeError:
        return False


def _write_metadata_attrs(attrs: Any, metadata: Dict[str, Any]) -> None:
    """Write `metadata` into an h5py attribute set.

    Values h5py cannot store are written as ``json.dumps(str(v))``, which
    `HDF5Storage.get_metadata` unwraps. A user string that is itself a JSON
    string literal (``'"quoted"'``) is JSON-encoded once more so that unwrap
    returns it unchanged; files written before v2.11.1 read as before.
    """
    for key, value in metadata.items():
        if isinstance(value, str) and _decodes_to_json_str(value):
            attrs[key] = json.dumps(value)
            continue
        try:
            attrs[key] = value
        except (TypeError, ValueError):
            attrs[key] = json.dumps(str(value))


class HDF5Storage(StorageBackend):
    """HDF5-based storage backend.

    Efficiently stores large arrays and structured data using HDF5 format.
    Ideal for numerical data, model coefficients, and time series.

    Examples
    --------
    >>> from pytcl.io import HDF5Storage
    >>> with HDF5Storage() as store:  # doctest: +SKIP
    ...     store.open("data.h5", mode="w")
    ...     store.store_array("gravity/egm96", coefficients)
    ...     store.store_scalar("header/version", 1)
    ...     result = store.retrieve_array("gravity/egm96")
    """

    def __init__(self) -> None:
        self._file = None
        self._path = None
        self._mode = None

    def open(self, path: str, mode: str = "r") -> None:
        """Open an HDF5 file.

        Parameters
        ----------
        path : str
            Path to HDF5 file
        mode : str, optional
            'r' (read), 'w' (write), 'a' (append). Default is 'r'.
        """
        self._path = Path(path)
        self._mode = mode
        self._file = h5py.File(str(self._path), mode=mode)

    def close(self) -> None:
        """Close the HDF5 file."""
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> "HDF5Storage":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def store_array(
        self,
        name: str,
        data: ArrayLike,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Store a numpy array as an HDF5 dataset.

        Parameters
        ----------
        name : str
            Dataset path (e.g., "groups/subgroup/data")
        data : ArrayLike
            Array to store
        metadata : dict, optional
            Metadata stored as HDF5 attributes

        Raises
        ------
        TypeError
            If `data` is an object array whose elements are not all ``str``,
            or has a structured dtype with an object field.

        Notes
        -----
        Unicode (``U``), ``datetime64`` and ``timedelta64`` arrays are stored
        as HDF5 opaque data tagged with their numpy dtype (h5py's mechanism
        for types HDF5 lacks): they round-trip exactly through h5py, but
        other HDF5 readers see opaque bytes. Object arrays of ``str`` are
        stored as variable-length UTF-8 strings. Before v2.13.0 the first
        three were refused, while ``SQLStorage`` accepted them.

        Storing over an existing name replaces it, which is the contract
        ``StorageBackend`` defines and what ``SQLStorage`` already did. This
        used to let h5py raise ``ValueError`` instead, so the same code worked
        against one backend and failed against the other (gh-21).
        """
        if self._file is None:
            raise RuntimeError("Storage file not open. Call open() first.")

        # Ensure parent groups exist
        self._ensure_groups(name)

        # Replace rather than let h5py refuse an existing name. Deleting the
        # dataset drops its attributes too, so the metadata below is a
        # replacement rather than a merge -- as the base class specifies.
        if name in self._file:
            del self._file[name]

        arr = np.asarray(data)
        _check_storable_dtype(arr)
        if arr.dtype == np.dtype(object):
            dataset = self._file.create_dataset(
                name, data=arr, dtype=h5py.string_dtype()
            )
        elif arr.dtype.kind in "UMm":
            # HDF5 has no type for these; h5py's opaque type tags the bytes
            # with the numpy dtype and reads them back as that dtype.
            dataset = self._file.create_dataset(
                name, data=arr.astype(h5py.opaque_dtype(arr.dtype))
            )
        else:
            dataset = self._file.create_dataset(name, data=arr)

        # Store metadata as attributes
        if metadata:
            _write_metadata_attrs(dataset.attrs, metadata)

    def retrieve_array(self, name: str) -> NDArray[Any]:
        """Retrieve a stored array.

        Parameters
        ----------
        name : str
            Dataset path

        Returns
        -------
        ndarray
            The stored array. Variable-length string datasets read back as
            object arrays of ``str`` (they used to come back as ``bytes``).
        """
        if self._file is None:
            raise RuntimeError("Storage file not open. Call open() first.")

        if name not in self._file:
            raise KeyError(f"Dataset '{name}' not found in HDF5 file")

        dataset = self._file[name]
        string_info = h5py.check_string_dtype(dataset.dtype)
        if string_info is not None and string_info.length is None:
            # Variable-length strings: h5py returns bytes unless asked for
            # str, which is what was stored.
            return np.asarray(dataset.asstr()[()], dtype=object)
        return np.array(dataset)

    def store_scalar(
        self,
        name: str,
        value: Union[int, float, str, bool],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Store a scalar value, replacing any scalar already under that name.

        Parameters
        ----------
        name : str
            Scalar name/path
        value : scalar
            Value to store
        metadata : dict, optional
            Associated metadata
        """
        if self._file is None:
            raise RuntimeError("Storage file not open. Call open() first.")

        # Ensure parent groups exist
        self._ensure_groups(name)

        # Replace on collision, matching store_array and SQLStorage (the
        # gh-21 contract; this method was missed by that fix).
        if name in self._file:
            del self._file[name]

        # Store as dataset with shape ()
        if isinstance(value, np.generic):
            value = value.item()
        dataset = self._file.create_dataset(name, data=value)

        if metadata:
            _write_metadata_attrs(dataset.attrs, metadata)

    def retrieve_scalar(self, name: str) -> Union[int, float, str, bool]:
        """Retrieve a scalar value.

        Parameters
        ----------
        name : str
            Scalar name/path

        Returns
        -------
        Scalar value
        """
        if self._file is None:
            raise RuntimeError("Storage file not open. Call open() first.")

        if name not in self._file:
            raise KeyError(f"Scalar '{name}' not found in HDF5 file")

        value = self._file[name][()]
        # Handle bytes (HDF5 stores strings as bytes)
        if isinstance(value, bytes):
            return value.decode("utf-8")
        return value.item() if hasattr(value, "item") else value

    def store_group(self, name: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        """Create a group for organizing related datasets.

        Parameters
        ----------
        name : str
            Group path
        metadata : dict, optional
            Group-level metadata
        """
        if self._file is None:
            raise RuntimeError("Storage file not open. Call open() first.")

        # Create groups recursively if they don't already exist
        if name not in self._file:
            self._file.create_group(name)

        if metadata:
            _write_metadata_attrs(self._file[name].attrs, metadata)

    def list_keys(self, group: str = "/") -> List[str]:
        """List datasets and groups in a location.

        Parameters
        ----------
        group : str, optional
            Group path. Default is root.

        Returns
        -------
        list of str
            Keys in the group
        """
        if self._file is None:
            raise RuntimeError("Storage file not open. Call open() first.")

        try:
            return list(self._file[group].keys())
        except KeyError as err:
            raise KeyError(f"Group '{group}' not found in HDF5 file") from err

    def get_metadata(self, name: str) -> Dict[str, Any]:
        """Get metadata for a dataset or group.

        Parameters
        ----------
        name : str
            Dataset/group name

        Returns
        -------
        dict
            Metadata attributes. String values round-trip exactly, including
            strings that look like JSON (``'"quoted"'``, ``'123'``).

        Notes
        -----
        Before v2.11.1 a user string that was a JSON string literal, such
        as ``'"quoted"'``, was stored unescaped and read back as
        ``'quoted'``. Files written by those versions are indistinguishable
        from a stored non-native value and still read that way.
        """
        if self._file is None:
            raise RuntimeError("Storage file not open. Call open() first.")

        if name not in self._file:
            raise KeyError(f"'{name}' not found in HDF5 file")

        obj = self._file[name]
        metadata = {}

        for key, value in obj.attrs.items():
            if isinstance(value, str):
                # store_* serializes non-native values as json.dumps(str(v)),
                # which always decodes back to a str, and escapes user strings
                # of that form (_write_metadata_attrs). Only reverse that case;
                # leave user strings that happen to parse as JSON (e.g. "123",
                # "true") untouched so string metadata round-trips exactly.
                try:
                    parsed = json.loads(value)
                    metadata[key] = parsed if isinstance(parsed, str) else value
                except (json.JSONDecodeError, TypeError):
                    metadata[key] = value
            else:
                metadata[key] = value

        return metadata

    def delete(self, name: str) -> None:
        """Delete a dataset or group.

        Parameters
        ----------
        name : str
            Dataset/group path
        """
        if self._file is None:
            raise RuntimeError("Storage file not open. Call open() first.")

        if name in self._file:
            del self._file[name]

    def flush(self) -> None:
        """Ensure all data is written to disk."""
        if self._file is not None:
            self._file.flush()

    def _ensure_groups(self, path: str, is_group: bool = False) -> None:
        """Ensure parent groups exist, creating them if needed.

        Parameters
        ----------
        path : str
            Full path to dataset or group
        is_group : bool, optional
            If True, treat path as group. Default treats as dataset path.
        """
        if "/" not in path:
            return

        # Get parent path
        if is_group:
            parent = path
        else:
            parent = path.rsplit("/", 1)[0]

        # Both callers reject a closed file before reaching here; this states
        # the precondition for the type checker rather than re-validating it.
        assert self._file is not None

        if parent and parent != "/" and parent not in self._file:
            self._file.create_group(parent)
