"""Flatten BALM truck parking XML into a table."""

from eathlete.filepaths_config import PROJECT_DIR

import pandas as pd
from xml.etree.ElementTree import parse

RAW_DATA_PATH = PROJECT_DIR + "/data/raw/04_BALM_Parking_Locations/"

# Define the namespaces for the XML
namespaces = {
    'd2': 'http://datex2.eu/schema/2/2_0',
    'xsi': 'http://www.w3.org/2001/XMLSchema-instance'
}

# Parse the XML file
tree = parse(RAW_DATA_PATH + "ITP_StatischeDaten_bundesweit_20220513_1357.xml")
root = tree.getroot()


def read_in_04_balm_parking_locations():
    """
    Dataset contains information on TRUCK parking locations,
    i.e. "numberOfSpaces" indicates the number of truck paring spots.

    :return: parking_locations: pd.DataFrame
    """

    data = []
    for parking_record in root.findall('.//d2:parkingRecord', namespaces):
        record_data = {
            "parkingRecordId": parking_record.attrib.get("id"),
            "parkingRecordVersion": parking_record.attrib.get("version"),
            "parkingName": None,
            "parkingDescription": None,
            "numberOfSpaces": None,
            "operatorName": None,
            "latitude": None,
            "longitude": None,
            "operatorPhoneNumber": None,
            "operatorFaxNumber": None,
            "operatorUrl": None,
            "freeOfCharge": None,
            "parkingReservation": None,
            "parkingSiteAddressStreet": None,
            "parkingSiteAddressCity": None,
            "country": None,
            "parkingSecurity": [],
        }

        # Extract top-level elements
        parking_name_elem = parking_record.find('.//d2:parkingName//d2:value', namespaces)
        if parking_name_elem is not None:
            record_data["parkingName"] = parking_name_elem.text

        parking_desc_elem = parking_record.find('.//d2:parkingDescription//d2:value', namespaces)
        if parking_desc_elem is not None:
            record_data["parkingDescription"] = parking_desc_elem.text

        number_of_spaces_elem = parking_record.find('.//d2:parkingNumberOfSpaces', namespaces)
        if number_of_spaces_elem is not None:
            record_data["numberOfSpaces"] = number_of_spaces_elem.text

        # Operator information
        operator_elem = parking_record.find('.//d2:operator', namespaces)
        if operator_elem is not None:
            operator_name_elem = operator_elem.find('.//d2:contactOrganisationName//d2:value', namespaces)
            if operator_name_elem is not None:
                record_data["operatorName"] = operator_name_elem.text

            operator_phone_elem = operator_elem.find('.//d2:contactDetailsTelephoneNumber', namespaces)
            if operator_phone_elem is not None:
                record_data["operatorPhoneNumber"] = operator_phone_elem.text

            operator_fax_elem = operator_elem.find('.//d2:contactDetailsFax', namespaces)
            if operator_fax_elem is not None:
                record_data["operatorFaxNumber"] = operator_fax_elem.text

            operator_url_elem = operator_elem.find('.//d2:urlLinkAddress', namespaces)
            if operator_url_elem is not None:
                record_data["operatorUrl"] = operator_url_elem.text

        # Location information
        latitude_elem = parking_record.find('.//d2:pointCoordinates//d2:latitude', namespaces)
        longitude_elem = parking_record.find('.//d2:pointCoordinates//d2:longitude', namespaces)
        if latitude_elem is not None and longitude_elem is not None:
            record_data["latitude"] = latitude_elem.text
            record_data["longitude"] = longitude_elem.text

        # Free of charge information
        free_of_charge_elem = parking_record.find('.//d2:freeOfCharge', namespaces)
        if free_of_charge_elem is not None:
            record_data["freeOfCharge"] = True#free_of_charge_elem.text

        # Equipment and Service Facilities
        equipment_and_services = {}
        for facility in parking_record.findall('.//d2:parkingEquipmentOrServiceFacility', namespaces):
            equipment_elem = facility.find('.//d2:equipmentType', namespaces)
            service_facility_elem = facility.find('.//d2:serviceFacilityType', namespaces)

            if equipment_elem is not None:
                equipment_key = f"equipment_{equipment_elem.text}"
                equipment_and_services[equipment_key] = True

            if service_facility_elem is not None:
                service_key = f"service_{service_facility_elem.text}"
                equipment_and_services[service_key] = True

        # Add the equipment and service details as columns
        record_data.update(equipment_and_services)

        # Group of parking spaces
        group_spaces_data = {}
        for group_space in parking_record.findall('.//d2:groupOfParkingSpaces', namespaces):
            vehicle_elem = group_space.find('.//d2:vehicleType', namespaces)
            load_type_elem = group_space.find('.//d2:loadType2', namespaces)
            num_spaces_elem = group_space.find('.//d2:parkingNumberOfSpaces', namespaces)

            if vehicle_elem is not None:
                group_key = f"group_{vehicle_elem.text}_spaces"
                group_spaces_data[group_key] = num_spaces_elem.text if num_spaces_elem is not None else 0

            if load_type_elem is not None:
                group_key = f"group_{load_type_elem.text}_spaces"
                group_spaces_data[group_key] = num_spaces_elem.text if num_spaces_elem is not None else 0

        # Add the group spaces details as columns
        record_data.update(group_spaces_data)

        # Reservation information
        reservation_elem = parking_record.find('.//d2:parkingReservation', namespaces)
        if reservation_elem is not None:
            record_data["parkingReservation"] = reservation_elem.text

        # Parking Site Address
        address_elem = parking_record.find('.//d2:parkingSiteAddress', namespaces)
        if address_elem is not None:
            street_elem = address_elem.find('.//d2:contactDetailsStreet', namespaces)
            city_elem = address_elem.find('.//d2:contactDetailsCity//d2:value', namespaces)
            country_elem = address_elem.find('.//d2:country', namespaces)

            if street_elem is not None:
                record_data["parkingSiteAddressStreet"] = street_elem.text
            if city_elem is not None:
                record_data["parkingSiteAddressCity"] = city_elem.text
            if country_elem is not None:
                record_data["country"] = country_elem.text

        # Parking Security
        for security in parking_record.findall('.//d2:parkingSecurity', namespaces):
            if security is not None:
                record_data["parkingSecurity"].append(security.text)

        # Flatten parking security to a comma-separated string
        record_data["parkingSecurity"] = ', '.join(record_data["parkingSecurity"])

        # Append this record's data to the list
        data.append(record_data)

    # Convert the collected data to a DataFrame
    parking_locations = pd.DataFrame(data)
    parking_locations.fillna(False, inplace=True)  # replace nan with False
    parking_locations[["numberOfSpaces", "longitude", "latitude"]] = parking_locations[
        ["numberOfSpaces", "longitude", "latitude"]].apply(pd.to_numeric, axis=1)

    return parking_locations

