"""Deciding what a failing test means.

Each distinct failure goes through a code precheck, analysis by the investigator,
and Phase 3 verification gates (three reruns for flakiness, an independent verifier,
and test minimisation). Phase 4 replaces the one-call analysis with the investigator
agent.
"""
