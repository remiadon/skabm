"""SPARQL plumbing for the simulator: namespaces.  ``math:`` is fastrdf's own XPath
math (``math:exp``, ``math:log``, ``math:pow``), ``geof:`` its GeoSPARQL,
and a draw is SPARQL's ``RAND()``.  Rules are
``skabm.dsl`` dicts, compiled by ``dsl.sparql``; mapping is ``skabm.template``'s.
"""

from __future__ import annotations

EX_NS = "http://example.net/skabm#"
DEF_NS = "urn:fastrdf_default:"
MATH_NS = "http://www.w3.org/2005/xpath-functions/math#"  # built into fastrdf
GEO_NS = "http://www.opengis.net/ont/geosparql#"
GEOF_NS = "http://www.opengis.net/def/function/geosparql/"

_PREFIXES = (
    f"PREFIX ex:<{EX_NS}>\n"
    f"PREFIX def:<{DEF_NS}>\n"
    f"PREFIX math:<{MATH_NS}>\n"
    f"PREFIX geo:<{GEO_NS}>\n"
    f"PREFIX geof:<{GEOF_NS}>\n"
    "PREFIX uom:<http://www.opengis.net/def/uom/OGC/1.0/>\n"
    "PREFIX xsd:<http://www.w3.org/2001/XMLSchema#>\n"
    "PREFIX fastrdf:<https://datatreehouse.github.io/fastrdf/vocab#>\n"
)


# maplib associated equal-precedence operators to the right (``?a - ?b + ?c`` as
# ``?a - (?b + ?c)``), silently; fastrdf follows the grammar, and ``dsl.sparql`` still
# brackets every operation.
