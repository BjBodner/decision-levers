"""Authored option text for Banking77-20 (written WITHOUT looking at dev items; intent names only).

definition : one-line definition (P1; also the 'descriptors' channel in Z9)
not_for    : contrastive clause naming the nearest confusable intent (P2)
generated  : CuPL-style richer description in a different voice (Z10; 'LLM-written' = written by Claude)
natural    : natural-language label used by Z1/Z6/Z9 ('names' channel without snake_case)
"""
from __future__ import annotations

T = {
    "balance_not_updated_after_bank_transfer": dict(
        natural="balance not updated after a bank transfer",
        definition="The customer made a bank transfer but their account balance has not changed to reflect it.",
        not_for="Not about a transfer that failed, is pending, or was not received by someone else.",
        generated="A customer says they sent money into their own account by bank transfer, yet the balance still shows the old amount or the funds have not appeared."),
    "beneficiary_not_allowed": dict(
        natural="beneficiary not allowed",
        definition="The customer cannot add or send money to a beneficiary because the app says the beneficiary is not allowed.",
        not_for="Not about a transfer that was declined or failed for other reasons.",
        generated="A customer is blocked when trying to save or pay a particular recipient, and the app rejects that payee as not permitted."),
    "card_acceptance": dict(
        natural="where the card is accepted",
        definition="The customer asks where or by which merchants, shops or ATMs the card is accepted.",
        not_for="Not about which card types or currencies are supported, and not about a declined payment.",
        generated="A customer wants to know if their card will work in certain shops, countries, online stores or cash machines before using it."),
    "card_payment_not_recognised": dict(
        natural="card payment not recognised",
        definition="The customer sees a card payment in their history that they do not recognise.",
        not_for="Not about a payment that used the wrong exchange rate or was declined.",
        generated="A customer spots a charge on their statement they never made and worries it could be fraud or a mistaken merchant."),
    "card_payment_wrong_exchange_rate": dict(
        natural="card payment charged at the wrong exchange rate",
        definition="The customer says a card payment was converted at an incorrect exchange rate.",
        not_for="Not a general question about the exchange rate, and not about cash withdrawals.",
        generated="A customer paid by card in a foreign currency and believes the amount taken from their account used a bad or unexpected conversion rate."),
    "declined_card_payment": dict(
        natural="card payment declined",
        definition="The customer's card payment was declined or rejected at a shop or online.",
        not_for="Not about a declined bank transfer, and not about an unrecognised payment.",
        generated="A customer tried to pay with their card and the terminal or website refused the payment."),
    "declined_transfer": dict(
        natural="transfer declined",
        definition="The customer's bank transfer was declined or rejected by the system.",
        not_for="Not about a card payment being declined, and not about a transfer that is only pending or failed later.",
        generated="A customer tried to send money to someone and the transfer was refused right away instead of being processed."),
    "exchange_rate": dict(
        natural="exchange rate",
        definition="The customer asks what exchange rate applies or how exchange rates are set.",
        not_for="Not a complaint that a specific payment used the wrong rate.",
        generated="A customer wants general information about currency conversion rates, how they are calculated, or what they are today."),
    "failed_transfer": dict(
        natural="transfer failed",
        definition="The customer's bank transfer did not go through and is reported as failed.",
        not_for="Not about a transfer that was declined up front, is still pending, or never reached the recipient.",
        generated="A customer sent a transfer that ended in a failure status and the money did not leave as intended."),
    "get_physical_card": dict(
        natural="how to get a physical card",
        definition="The customer asks how, or whether, they can get a physical card in the first place.",
        not_for="Not an explicit request to place an order for a card now.",
        generated="A customer only has a virtual card and asks how to obtain a plastic card, where to find it, or if one is available."),
    "order_physical_card": dict(
        natural="order a physical card",
        definition="The customer says they want to order a physical card, or asks how to place the order.",
        not_for="Not a general question about whether physical cards exist or how to get one.",
        generated="A customer states they would like a physical card sent to them and wants to place the order."),
    "pending_transfer": dict(
        natural="transfer pending",
        definition="The customer's transfer is showing as pending and they ask why it has not completed.",
        not_for="Not a general question about how long transfers take, and not a failed transfer.",
        generated="A customer sees a transfer stuck in a pending state and wants to know what is holding it up."),
    "receiving_money": dict(
        natural="receiving money",
        definition="The customer asks how they can receive money into their account.",
        not_for="Not about topping up with a card or about a transfer they sent that has not arrived.",
        generated="A customer wants to know how other people or employers can pay money into their account, and what details to share."),
    "supported_cards_and_currencies": dict(
        natural="supported cards and currencies",
        definition="The customer asks which card types and which currencies are supported.",
        not_for="Not about where a card is accepted by merchants.",
        generated="A customer asks if Visa or Mastercard are available and which currencies they can hold or spend."),
    "top_up_failed": dict(
        natural="top-up failed",
        definition="The customer's attempt to top up their account failed or did not work.",
        not_for="Not a question about how to top up by card.",
        generated="A customer tried to add money to their account and the top-up did not succeed."),
    "topping_up_by_card": dict(
        natural="topping up by card",
        definition="The customer asks how to top up their account using a bank card.",
        not_for="Not a report that a top-up already failed.",
        generated="A customer wants to add funds using their debit or credit card and asks how that works."),
    "transfer_into_account": dict(
        natural="transfer into account",
        definition="The customer asks how to transfer money into their account from another bank or account.",
        not_for="Not about receiving payments from others or about a transfer that has not shown up.",
        generated="A customer wants to move their own money from another account into this account and needs the steps."),
    "transfer_not_received_by_recipient": dict(
        natural="transfer not received by the recipient",
        definition="The customer sent a transfer but the person they paid says they have not received it.",
        not_for="Not about the customer's own balance not updating, and not a general question about transfer duration.",
        generated="A customer paid someone by transfer and the recipient insists the money never arrived."),
    "transfer_timing": dict(
        natural="how long a transfer takes",
        definition="The customer asks how long a transfer takes to complete.",
        not_for="Not about a specific transfer that is stuck as pending or that was not received.",
        generated="A customer wants to know the usual time frame for a transfer to reach its destination."),
    "verify_my_identity": dict(
        natural="verify my identity",
        definition="The customer asks how to verify their identity or which documents are needed.",
        not_for="Not a report that the verification attempt could not be completed.",
        generated="A customer is asked to prove who they are and wants to know the process and what to provide."),
}

# 40 unrelated words for the WaffleCLIP-style random-descriptor control (Z4)
RANDOM_WORDS = ("lantern walnut glacier trombone harbor cactus violet anchor pebble saddle meadow turbine mosaic "
                "pudding compass orchard velvet ladder harvest thimble cobweb marble parsley whistle quartz bonnet "
                "tundra ribbon cricket lagoon fennel kettle pillar sphinx mitten bramble tulip canyon biscuit "
                "dagger").split()
