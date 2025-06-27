# -*- coding: utf-8 -*-
"""
@File: $NAME.py
@Author: 10045
@Date: 2025/6/23
@Description: Brief description of this module's purpose.
"""


# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========

# ========== Third-Party Packages ==========

# ========== Internal Application Modules ==========

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================

# ===================================================================
#                             UTILS
# ===================================================================

# ===================================================================
#                             CLASS: ClassName
# ===================================================================

class ClassName:
"""
| Layer | Comment
Style | Purpose |
| ----- | ----------------------------------------------------------------------- | ----------------------------------- |
| L1 |

# ===================================================================
#                             IMPORTS
# ===================================================================

| L2 |
# ========== Standard Library ==========                                          
| L3 |
# ------------------------------------------------------------------ #
#                       _validate
# ------------------------------------------------------------------ #
# ---------- Initialize status ----------
| L4 | `  # ~~~~~~ ... ~~~~~~`
| L5 | `  # >>>>>> ... <<<<<<`
"""


    # ------------------------------------------------------------------ #
    #                       Constructor
    # ------------------------------------------------------------------ #
    def __init__(self, param1):
        """
        Initialize the object.
        """
        self.param1 = param1

        # ---------- Initialize status ----------
        self._status = "idle"

    # ------------------------------------------------------------------ #
    #                       Public API Methods
    # ------------------------------------------------------------------ #
    def run(self, input_data):
        """
        Main entry point for external calls.
        """
        # ~~~~~~ Validate input ~~~~~~
        self._validate(input_data)

        # ~~~~~~ Core processing ~~~~~~
        result = self._process(input_data)

        # ~~~~~~ Output result ~~~~~~
        self._output(result)

    # ------------------------------------------------------------------ #
    #                       Internal Methods
    # ------------------------------------------------------------------ #

    # ---------- _validate ----------
    def _validate(self, input_data):
        """
        Validate incoming data.
        """
        # ~~~~~~ Check for empty ~~~~~~
        if not input_data:
            raise ValueError("input_data cannot be empty")

        # ~~~~~~ Check type ~~~~~~
        if not isinstance(input_data, list):
            raise TypeError("input_data must be of type list")

    # ---------- _process ----------
    def _process(self, input_data):
        """
        Process input data.
        """
        # ~~~~~~ Clean input ~~~~~~
        cleaned = [str(i).strip() for i in input_data]

        # ~~~~~~ Transform data ~~~~~~
        transformed = [i.upper() for i in cleaned]

        return transformed

    # ---------- _output ----------
    def _output(self, result):
        """
        Output or save processed result.
        """
        # ~~~~~~ Print to console ~~~~~~
        print("Result:", result)

        # ~~~~~~ Write to file ~~~~~~
        file_path = "output.txt"

        # >>>>>> Writing to file begins <<<<<<
        with open(file_path, "w", encoding="utf-8") as f:
            for line in result:
                f.write(line + "\n")
        # >>>>>> Writing to file ends <<<<<<

    # ------------------------------------------------------------------ #
    #                       Utility Methods / Static Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _helper(text):
        """
        Utility method: cleans up text.
        """
        return text.strip()
# ===================================================================
#                             MAIN
# ===================================================================