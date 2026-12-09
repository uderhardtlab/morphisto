"""Class colours of notebook F and the reviews it uses: red positive, grey
negative, everywhere -- layers and points (RGBA), buttons, text and plots
(hex, dark enough for white text).  Blue for no class: an 'unsure' blind
call, unclassified cells.  Other markings (pairs, highlights) avoid them.
"""

POSITIVE_RGBA = (1.0, 0.15, 0.15, 1.0)
NEGATIVE_RGBA = (0.6, 0.6, 0.6, 1.0)
POSITIVE_HEX = '#d32f2f'
NEGATIVE_HEX = '#616161'
NO_CLASS_HEX = '#1976d2'


def button_style(hex_colour: str) -> str:
    """Qt style sheet of a class button."""
    return f'background-color: {hex_colour}; color: white; font-weight: bold;'


POSITIVE_BUTTON = button_style(POSITIVE_HEX)
NEGATIVE_BUTTON = button_style(NEGATIVE_HEX)
