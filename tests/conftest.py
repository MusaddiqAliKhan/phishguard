"""Shared pytest configuration and fixtures."""

import os
import sys

# Ensure the project root is on the path so imports work
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
