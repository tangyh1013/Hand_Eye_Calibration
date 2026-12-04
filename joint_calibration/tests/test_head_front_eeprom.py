import binascii
import struct

import pytest

from eno_calibration.adapters.sdkpy.head_front_eeprom import decode_eeprom


def calibration_image():
    data = bytearray(0xCE)
    data[:2] = b'\xa5\x5a'
    data[5:16] = b'HEAD-STEREO'
    optics = [1200., 1204., 812., 631., -.02, .01, 0., 1., 0., 0., .001, -.002,
              1632., 1264., .2, .5, .8]
    struct.pack_into('<17f', data, 0x28, *optics)
    struct.pack_into('<17f', data, 0x6C, *optics)
    struct.pack_into('<7f', data, 0xB0, 0., 0., 0., 1., 60., 0., 0.)
    struct.pack_into('<H', data, 0xCC, binascii.crc_hqx(data[5:0xCC], 0xFFFF))
    return data


def test_head_eeprom_reports_original_crc_when_mismatch_is_allowed():
    data = calibration_image()
    expected, verified = decode_eeprom(data)
    data[-1] ^= 0x80

    with pytest.raises(ValueError, match='CRC'):
        decode_eeprom(data)

    decoded, evidence = decode_eeprom(data, allow_crc_mismatch=True)
    assert decoded == expected
    assert evidence['stored'] != evidence['calculated']
    assert evidence['calculated'] == verified['calculated']
    assert evidence['matches'] is False
    assert decoded.translation_m == (.06, 0., 0.)


def test_head_eeprom_keeps_structure_validation_when_ignoring_crc():
    data = calibration_image()
    data[0] = 0
    with pytest.raises(ValueError, match='SOF'):
        decode_eeprom(data, allow_crc_mismatch=True)
