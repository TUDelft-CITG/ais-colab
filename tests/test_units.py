"""The `units` strings we write are UDUNITS syntax; pint reads them through cf-xarray."""
import cf_xarray.units  # noqa: F401 -- adds UDUNITS syntax to pint's application registry
import pint
import pytest


@pytest.mark.parametrize("units", ["knot", "m s-1", "m", "s", "degree"])
def test_udunits_strings_are_read(units):
    pint.application_registry.get().parse_units(units)


def test_knot_to_metres_per_second():
    ureg = pint.application_registry.get()
    assert ureg.Quantity(1.0, "knot").to("m s-1").magnitude == pytest.approx(1852 / 3600)
