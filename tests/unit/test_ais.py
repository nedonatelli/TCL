"""Tests for AIS decoding (`pytcl.transponders.ais`).

Vector provenance
------------------
``VDM_TYPE1`` is the widely published NMEA test sentence for a type-1
position report (San Francisco Bay AISDeco/gpsd sample); it is cross-checked
against pyais itself below rather than trusted blind.

``VDM_TYPE5_1`` / ``VDM_TYPE5_2`` are NOT copied from a web page: the
installed pyais 3.2.1 wheel ships no ``tests/`` directory (verified via
``find .venv/lib/python*/site-packages/pyais`` -- only the library modules
are present), so per the task brief's fallback this pair was constructed with
pyais's own encoder (``pyais.encode.encode_dict``) for a type-5 static/voyage
message and round-tripped through ``pyais.decode`` to confirm it reassembles
and decodes correctly before being pasted here. Regenerate an equivalent pair
with ``pyais.encode.encode_dict({"msg_type": 5, ...})`` if these ever need
replacing.
"""

import numpy as np
import pytest

pytest.importorskip("pyais")

from pytcl.transponders.ais import (
    ais_position_reports,
    decode_ais,
    nmea_checksum,
)

# Standard type-1 position report test sentence (widely published vector).
VDM_TYPE1 = "!AIVDM,1,1,,B,15M67FC000G?ufbE`FepT@3n00Sa,0*5C"
# Two-part type-5 static/voyage message, constructed with pyais.encode and
# verified via pyais.decode (see module docstring above).
VDM_TYPE5_1 = (
    "!AIVDM,2,1,0,A,51mg=5@2:N2T48<@000EHE:0LUHDp00000000000<PN::5Wd0ODSm51DQ0C@,0*27"
)
VDM_TYPE5_2 = "!AIVDM,2,2,0,A,00000000000,2*24"


class TestDecode:
    def test_type1_position(self):
        msgs = decode_ais(VDM_TYPE1)
        assert len(msgs) == 1
        assert msgs[0].msg_type == 1
        assert msgs[0].mmsi > 0

    def test_multipart_assembly(self):
        msgs = decode_ais(VDM_TYPE5_1 + "\n" + VDM_TYPE5_2)
        assert len(msgs) == 1
        assert msgs[0].msg_type == 5

    def test_garbage_lines_skipped_not_fatal(self):
        msgs = decode_ais("not an nmea line\n" + VDM_TYPE1 + "\nanother bad line")
        assert len(msgs) == 1


class TestPositionReports:
    def test_arrays_and_units(self):
        rep = ais_position_reports(VDM_TYPE1)
        assert rep.lat.dtype == np.float64
        assert abs(rep.lat[0]) < np.pi / 2 + 1e-9  # radians, not degrees
        assert abs(rep.lon[0]) < np.pi + 1e-9
        # cross-check against pyais directly: same sentence, degrees->radians
        import pyais

        decoded = pyais.decode(VDM_TYPE1)
        assert rep.lat[0] == pytest.approx(np.radians(decoded.lat), abs=0)
        assert rep.sog[0] == pytest.approx(decoded.speed * 0.514444, rel=1e-9)

    def test_non_position_messages_excluded(self):
        rep = ais_position_reports(VDM_TYPE5_1 + "\n" + VDM_TYPE5_2)
        assert len(rep.mmsi) == 0


class TestSentinels:
    """ITU-R M.1371 sentinels -> NaN.

    pyais 3.2.1 does not normalize these itself -- it returns the raw
    sentinel values unchanged (verified empirically: encoding a type-1
    message with lat=91.0, lon=181.0, speed=102.3 (1023 decideci-knots),
    course=360.0 (3600 decidegrees) and heading=511 and decoding it back
    with ``pyais.decode`` returns exactly those values, not ``None`` or
    ``nan``). `ais_position_reports` must do the normalization itself.
    """

    def test_all_sentinels_become_nan(self):
        import pyais
        from pyais.encode import encode_dict

        sentences = encode_dict(
            {
                "type": 1,
                "mmsi": 123456789,
                "lat": 91.0,
                "lon": 181.0,
                "speed": 102.3,
                "course": 360.0,
                "heading": 511,
            },
            talker_id="AI",
            sentence_type="VDM",
        )
        nmea_text = "\n".join(sentences)

        # Confirm pyais itself does not normalize these (documents the
        # empirical behavior this module normalizes away).
        raw = pyais.decode(*sentences)
        assert raw.lat == 91.0
        assert raw.lon == 181.0
        assert raw.speed == 102.3
        assert raw.course == 360.0
        assert raw.heading == 511

        rep = ais_position_reports(nmea_text)
        assert len(rep.mmsi) == 1
        assert np.isnan(rep.lat[0])
        assert np.isnan(rep.lon[0])
        assert np.isnan(rep.sog[0])
        assert np.isnan(rep.cog[0])
        assert np.isnan(rep.heading[0])

    def test_no_times_given_yields_nan_t(self):
        rep = ais_position_reports(VDM_TYPE1)
        assert len(rep.t) == 1
        assert np.isnan(rep.t[0])

    def test_times_given_align_with_position_reports(self):
        msgs = decode_ais(VDM_TYPE1 + "\n" + VDM_TYPE1)
        rep = ais_position_reports(msgs, times=[10.0, 20.0])
        assert rep.t.tolist() == [10.0, 20.0]


class TestClassBPositionReports:
    """Type-18 (Class B) and type-19 (Class B extended) position reports.

    Carried over from Task 4's review: the reviewer verified units and
    sentinel handling for these two message types by hand, ad hoc, against
    sentences built with ``pyais.encode.encode_dict`` -- this class turns
    that empirical proof into a permanent regression test. Sentences are
    built here (not pasted from a web page) for the same reason as
    ``VDM_TYPE5_1``/``VDM_TYPE5_2`` above: the installed pyais wheel ships
    no ``tests/`` directory to source published vectors from.
    """

    def test_type18_units(self):
        from pyais.encode import encode_dict

        sentences = encode_dict(
            {
                "type": 18,
                "mmsi": 111222333,
                "lat": 59.913,
                "lon": 10.752,
                "speed": 12.3,
                "course": 87.4,
                "heading": 90,
            },
            talker_id="AI",
            sentence_type="VDM",
        )
        nmea_text = "\n".join(sentences)

        msgs = decode_ais(nmea_text)
        assert len(msgs) == 1
        assert msgs[0].msg_type == 18
        assert msgs[0].mmsi == 111222333

        import pyais

        decoded = pyais.decode(*sentences)
        rep = ais_position_reports(nmea_text)
        assert len(rep.mmsi) == 1
        assert rep.mmsi[0] == 111222333
        assert rep.lat[0] == pytest.approx(np.radians(decoded.lat), abs=0)
        assert rep.lon[0] == pytest.approx(np.radians(decoded.lon), abs=0)
        assert rep.sog[0] == pytest.approx(decoded.speed * 0.514444, rel=1e-9)
        assert rep.cog[0] == pytest.approx(np.radians(decoded.course), abs=0)
        assert rep.heading[0] == pytest.approx(np.radians(decoded.heading), abs=0)

    def test_type19_units(self):
        from pyais.encode import encode_dict

        sentences = encode_dict(
            {
                "type": 19,
                "mmsi": 444555666,
                "lat": 60.391,
                "lon": 5.322,
                "speed": 8.7,
                "course": 210.5,
                "heading": 205,
            },
            talker_id="AI",
            sentence_type="VDM",
        )
        nmea_text = "\n".join(sentences)

        msgs = decode_ais(nmea_text)
        assert len(msgs) == 1
        assert msgs[0].msg_type == 19
        assert msgs[0].mmsi == 444555666

        import pyais

        decoded = pyais.decode(*sentences)
        rep = ais_position_reports(nmea_text)
        assert len(rep.mmsi) == 1
        assert rep.mmsi[0] == 444555666
        assert rep.lat[0] == pytest.approx(np.radians(decoded.lat), abs=0)
        assert rep.lon[0] == pytest.approx(np.radians(decoded.lon), abs=0)
        assert rep.sog[0] == pytest.approx(decoded.speed * 0.514444, rel=1e-9)
        assert rep.cog[0] == pytest.approx(np.radians(decoded.course), abs=0)
        assert rep.heading[0] == pytest.approx(np.radians(decoded.heading), abs=0)

    def test_type18_and_type19_sentinels_become_nan(self):
        from pyais.encode import encode_dict

        for msg_type, mmsi in ((18, 111222333), (19, 444555666)):
            sentences = encode_dict(
                {
                    "type": msg_type,
                    "mmsi": mmsi,
                    "lat": 91.0,
                    "lon": 181.0,
                    "speed": 102.3,
                    "course": 360.0,
                    "heading": 511,
                },
                talker_id="AI",
                sentence_type="VDM",
            )
            nmea_text = "\n".join(sentences)

            rep = ais_position_reports(nmea_text)
            assert len(rep.mmsi) == 1
            assert np.isnan(rep.lat[0])
            assert np.isnan(rep.lon[0])
            assert np.isnan(rep.sog[0])
            assert np.isnan(rep.cog[0])
            assert np.isnan(rep.heading[0])


class TestLongRangeType27:
    """Type 27 (long-range broadcast, ITU-R M.1371-5 Table 76).

    ``_assemble_type27`` builds the sentence bit by bit from Table 76, so the
    decode tests do not depend on pyais's encoder; one test then checks that
    pyais's encoder produces the same sentence for the same fields. The
    sentinel and 62-knot cases are built with pyais.encode.
    """

    # (field, width in bits, value). Table 76: message ID 6, repeat 2, MMSI 30,
    # position accuracy 1, RAIM 1, navigation status 4, longitude 18 and
    # latitude 17 (signed, 1/10 minute), SOG 6 (knots), COG 9 (degrees),
    # GNSS position status 1, spare 1: 96 bits.
    FIELDS = (
        ("type", 6, 27),
        ("repeat", 2, 0),
        ("mmsi", 30, 206914217),
        ("accuracy", 1, 0),
        ("raim", 1, 0),
        ("status", 4, 2),
        ("lon", 18, 82214),
        ("lat", 17, 2904),
        ("sog", 6, 57),
        ("cog", 9, 167),
        ("gnss", 1, 0),
        ("spare", 1, 0),
    )

    @classmethod
    def _assemble_type27(cls):
        bits = "".join(
            format(value & ((1 << width) - 1), f"0{width}b")
            for _, width, value in cls.FIELDS
        )
        assert len(bits) == 96
        payload = "".join(
            chr(v + 48 if v < 40 else v + 56)
            for v in (int(bits[n : n + 6], 2) for n in range(0, 96, 6))
        )
        body = f"AIVDM,1,1,,A,{payload},0"
        return f"!{body}*{nmea_checksum('!' + body)}"

    @staticmethod
    def _sentinel_sentence():
        from pyais.encode import encode_dict

        (sentence,) = encode_dict(
            {
                "type": 27,
                "mmsi": 123456789,
                "lat": 91.0,
                "lon": 181.0,
                "speed": 63,
                "course": 511,
            },
            talker_id="AI",
            sentence_type="VDM",
        )
        return sentence

    def test_pyais_encoder_matches_the_hand_assembled_sentence(self):
        from pyais.encode import encode_dict

        (sentence,) = encode_dict(
            {
                "type": 27,
                "mmsi": 206914217,
                "accuracy": 0,
                "raim": 0,
                "status": 2,
                "lon": 82214 / 600,
                "lat": 2904 / 600,
                "speed": 57,
                "course": 167,
                "gnss": 0,
            },
            talker_id="AI",
            sentence_type="VDM",
        )
        assert sentence == self._assemble_type27()

    def test_decodes_hand_assembled_report(self):
        rep = ais_position_reports(self._assemble_type27())
        assert list(rep.mmsi) == [206914217]
        # 82214/600 = 137.0233333...; pyais may round it to 6 decimals,
        # which stays within rel=1e-8
        assert rep.lon[0] == pytest.approx(np.radians(82214 / 600), rel=1e-8, abs=0)
        assert rep.lat[0] == pytest.approx(np.radians(4.84), rel=1e-9, abs=0)
        assert rep.sog[0] == pytest.approx(57 * 0.514444, rel=1e-12, abs=0)
        assert rep.cog[0] == pytest.approx(np.radians(167.0), rel=1e-12, abs=0)

    def test_heading_is_nan(self):
        assert np.isnan(ais_position_reports(self._assemble_type27()).heading[0])

    def test_all_sentinels_become_nan(self):
        rep = ais_position_reports(self._sentinel_sentence())
        assert list(rep.mmsi) == [123456789]
        assert np.isnan(rep.lat[0])
        assert np.isnan(rep.lon[0])
        assert np.isnan(rep.sog[0])
        assert np.isnan(rep.cog[0])
        assert np.isnan(rep.heading[0])

    def test_mixed_with_type1_keeps_order_and_mmsis(self):
        text = "\n".join([VDM_TYPE1, self._assemble_type27(), VDM_TYPE1])
        rep = ais_position_reports(text)
        assert list(rep.mmsi) == [366053209, 206914217, 366053209]
        assert np.isnan(rep.heading[1])
        assert not np.isnan(rep.heading[0])

    def test_speed_of_62_knots_is_not_a_sentinel(self):
        from pyais.encode import encode_dict

        (sentence,) = encode_dict(
            {"type": 27, "mmsi": 5, "lat": 10.0, "lon": 20.0, "speed": 62},
            talker_id="AI",
            sentence_type="VDM",
        )
        assert ais_position_reports(sentence).sog[0] == pytest.approx(
            62 * 0.514444, rel=1e-12, abs=0
        )


class TestDependencyError:
    def test_dependency_error_without_pyais(self, monkeypatch):
        import pytcl.transponders.ais as mod

        monkeypatch.setattr(mod, "_import_pyais", mod._raise_missing)
        from pytcl.core.exceptions import DependencyError

        with pytest.raises(DependencyError, match="ais"):
            decode_ais(VDM_TYPE1)


class TestChecksumValidation:
    """``decode_ais`` validates the trailing ``*hh`` by default.

    Before this was added it validated nothing: ``IterMessages`` does not
    enforce ``NMEAMessage.is_valid``, so a corrupted sentence decoded to a
    plausible-looking position. The defect hid itself -- ``VDM_TYPE1`` was
    published here on channel A while carrying channel B's ``5C``, and
    passed only because nothing checked.
    """

    def test_the_canonical_vector_carries_a_valid_checksum(self):
        star = VDM_TYPE1.rfind("*")
        assert nmea_checksum(VDM_TYPE1) == VDM_TYPE1[star + 1 :]

    def test_corrupted_checksum_is_rejected(self):
        corrupted = VDM_TYPE1[:-2] + "00"
        assert decode_ais(corrupted) == []
        # ...and the payload really is otherwise decodable, so the rejection
        # is the checksum's doing and not an unrelated parse failure.
        assert len(decode_ais(corrupted, validate_checksum=False)) == 1

    def test_missing_checksum_is_rejected(self):
        assert decode_ais(VDM_TYPE1.split("*")[0]) == []

    def test_valid_sentence_still_decodes(self):
        msgs = decode_ais(VDM_TYPE1)
        assert len(msgs) == 1
        assert msgs[0].mmsi == 366053209

    def test_one_bad_line_does_not_discard_the_good_ones(self):
        text = "\n".join([VDM_TYPE1, VDM_TYPE1[:-2] + "00", VDM_TYPE1])
        assert len(decode_ais(text)) == 2

    def test_position_reports_forwards_the_flag(self):
        corrupted = VDM_TYPE1[:-2] + "00"
        assert len(ais_position_reports(corrupted).mmsi) == 0
        assert len(ais_position_reports(corrupted, validate_checksum=False).mmsi) == 1

    def test_nmea_checksum_ignores_the_leading_marker_and_trailing_hh(self):
        """Both forms of the same sentence must hash identically."""
        without = VDM_TYPE1[: VDM_TYPE1.rfind("*")]
        assert nmea_checksum(VDM_TYPE1) == nmea_checksum(without)

    def test_checksum_stops_at_the_first_star(self):
        assert nmea_checksum("$A*00*") == "41"
        assert nmea_checksum("$GPGLL,4916.45,N,12311.12,W,225444,A,*1D extra*x") == "1D"
        assert nmea_checksum(VDM_TYPE1 + "!x$y") == nmea_checksum(VDM_TYPE1)

    def test_unclosed_tag_block_is_not_stripped(self):
        assert nmea_checksum("\\unclosed $A*00") == "41"

    def test_trailing_text_does_not_break_validation(self):
        assert len(decode_ais(VDM_TYPE1 + "\r")) == 1
        assert decode_ais(VDM_TYPE1[:-2] + "00*") == []

    def test_tag_block_prefix_does_not_break_validation(self):
        """NMEA 4.10 TAG blocks precede the sentence and carry their own ``*hh``.

        The first cut of this validator hashed from position 0, so a
        TAG-blocked line hashed the tag as well and was rejected. That is
        6,774 of the 6,831 sentences in tests/fixtures/ais -- i.e. the
        validator would have discarded almost every real feed while passing
        the hand-written vector in this file.
        """
        tagged = "\\s:2573235,c:1786476163*02\\" + VDM_TYPE1
        assert nmea_checksum(tagged) == nmea_checksum(VDM_TYPE1)
        assert len(decode_ais(tagged)) == 1

        corrupted = tagged[:-2] + "00"
        assert decode_ais(corrupted) == []
