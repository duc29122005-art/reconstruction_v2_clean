from __future__ import annotations


class ContractError(ValueError):
    pass


class ContractValidationError(ContractError):
    pass


class ContractSchemaError(ContractError):
    pass


class ContractCompatibilityError(ContractError):
    pass


class ContractMigrationError(ContractError):
    pass


class OwnershipPolicyError(ContractValidationError):
    pass


class CoordinatePolicyError(ContractValidationError):
    pass


class ReasonCodeError(ContractValidationError):
    pass

