"""Mirrorfish CLI entrypoint."""

import click


@click.group()
@click.version_option(package_name="mirrorfish")
def cli():
    """Mirrorfish — AI agent simulation and lifecycle management."""
    pass
